import os
import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from geoclip import GeoCLIP
import reverse_geocoder as rg

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"⚡ Device: {device}")

# 1. LOAD BASELINE PREDICTIONS
baseline_csv = "submission_country_prior_v2_w0.7.csv"
if not os.path.exists(baseline_csv):
    raise FileNotFoundError(f"Missing {baseline_csv}!")

df_base = pd.read_csv(baseline_csv)
print(f"Loaded baseline predictions: {len(df_base)} rows")

base_coords = list(zip(df_base['pred_lat'].values, df_base['pred_lon'].values))
base_rg = rg.search(base_coords, mode=1)
base_countries = [r['cc'] for r in base_rg]

# 2. LOAD DATABASE FEATURES & COORDINATES
db_features_list, db_lats_list, db_lons_list = [], [], []

path_tr = "models/geoclip_train_features.npz" if os.path.exists("models/geoclip_train_features.npz") else "geoclip_train_features.npz"
data_tr = np.load(path_tr)
db_features_list.append(data_tr['features'] if 'features' in data_tr else data_tr['embeddings'])
db_lats_list.append(data_tr['lats'] if 'lats' in data_tr else data_tr['latitudes'])
db_lons_list.append(data_tr['lons'] if 'lons' in data_tr else data_tr['longitudes'])

path_ex = "models/openclip_external_features.npz" if os.path.exists("models/openclip_external_features.npz") else "openclip_external_features.npz"
data_ex = np.load(path_ex)
db_features_list.append(data_ex['features'] if 'features' in data_ex else data_ex['embeddings'])
db_lats_list.append(data_ex['lats'] if 'lats' in data_ex else data_ex['latitudes'])
db_lons_list.append(data_ex['lons'] if 'lons' in data_ex else data_ex['longitudes'])

db_feats = np.concatenate(db_features_list, axis=0).astype(np.float32)
db_lats = np.concatenate(db_lats_list, axis=0).astype(np.float32)
db_lons = np.concatenate(db_lons_list, axis=0).astype(np.float32)

print(f"🧠 Database Size: {db_feats.shape[0]:,} images")

def latlon_to_xyz(la, lo):
    lar, lor = np.radians(la), np.radians(lo)
    return np.stack([np.cos(lar)*np.cos(lor), np.cos(lar)*np.sin(lor), np.sin(lar)], axis=-1)

def xyz_to_latlon(xyz):
    xyz = xyz / np.maximum(np.linalg.norm(xyz, axis=-1, keepdims=True), 1e-8)
    return np.degrees(np.arcsin(np.clip(xyz[..., 2], -1, 1))), np.degrees(np.arctan2(xyz[..., 1], xyz[..., 0]))

db_xyz = latlon_to_xyz(db_lats, db_lons)
db_feats_t = torch.from_numpy(db_feats).to(device)
db_feats_t = F.normalize(db_feats_t, p=2, dim=-1)

# 3. EXTRACT TEST EMBEDDINGS
test_dir = 'test_images_sampled' if os.path.exists('test_images_sampled') else ('test_images' if os.path.exists('test_images') else 'test')

full = GeoCLIP().to(device).eval()
img_encoder = full.image_encoder
processor = img_encoder.image_processor

test_filenames = df_base['image_id'].values

class SimpleTestDataset(Dataset):
    def __init__(self, fnames, img_dir, proc): 
        self.fnames = fnames; self.img_dir = img_dir; self.proc = proc
    def __len__(self): return len(self.fnames)
    def __getitem__(self, idx):
        try:
            img = Image.open(os.path.join(self.img_dir, self.fnames[idx])).convert('RGB')
            return self.proc(images=img, return_tensors="pt")["pixel_values"].squeeze(0), idx, True
        except: 
            return torch.zeros(3, 224, 224), idx, False

loader = DataLoader(SimpleTestDataset(test_filenames, test_dir, processor), batch_size=32, shuffle=False)
test_embeds = torch.zeros((len(df_base), 768), dtype=torch.float32)

with torch.no_grad():
    for pvs, idxs, valids in loader:
        pvs = pvs.to(device)
        f = img_encoder(pvs)
        f = F.normalize(f, p=2, dim=-1)
        for i in range(len(idxs)):
            if valids[i]: 
                test_embeds[idxs[i].item()] = f[i].cpu()

test_embeds_t = test_embeds.to(device)

# 4. SPATIAL CONSENSUS RANSAC
print("\n🔮 Running Spatial-Consensus RANSAC across Top-50 Neighbors...")

K_NEIGHBORS = 50
SIGMA_KM = 400.0  # Cluster radius threshold in km

final_lats = df_base['pred_lat'].values.copy()
final_lons = df_base['pred_lon'].values.copy()
final_radii = df_base['pred_radius_km'].values.copy()

consensus_overrides = 0

with torch.no_grad():
    # Compute similarity matrix
    sim_matrix = torch.matmul(test_embeds_t, db_feats_t.T)
    topk_sims, topk_indices = torch.topk(sim_matrix, k=K_NEIGHBORS, dim=-1)
    
    topk_sims = topk_sims.cpu().numpy()
    topk_indices = topk_indices.cpu().numpy()

for i in range(len(df_base)):
    sims = topk_sims[i]
    indices = topk_indices[i]
    
    # Extract XYZ coordinates of the top 50 visual neighbors
    cand_xyz = db_xyz[indices] # (50, 3)
    
    # Compute pairwise spatial distances between all 50 neighbors
    dot_products = np.clip(np.dot(cand_xyz, cand_xyz.T), -1.0, 1.0)
    pairwise_dist_km = 6371.0 * np.arccos(dot_products) # (50, 50)
    
    # Softmax visual weights
    visual_weights = np.exp((sims - np.max(sims)) / 0.05)
    visual_weights /= np.sum(visual_weights)
    
    # Compute Spatial Density Score for each candidate
    spatial_kernel = np.exp(- (pairwise_dist_km ** 2) / (2 * (SIGMA_KM ** 2))) # (50, 50)
    density_scores = np.dot(spatial_kernel, visual_weights) # (50,)
    
    peak_idx = np.argmax(density_scores)
    peak_density = density_scores[peak_idx]
    
    # GATED CONSENSUS CONDITION: Peak density must prove spatial agreement!
    if peak_density >= 0.35:
        # Extract candidates that belong to the spatial consensus cluster
        cluster_mask = pairwise_dist_km[peak_idx] <= 500.0 # Within 500km of peak
        cluster_weights = visual_weights[cluster_mask]
        cluster_weights /= np.sum(cluster_weights)
        
        cluster_xyz = cand_xyz[cluster_mask]
        
        # Calculate unit-sphere centroid of consensus cluster
        consensus_xyz = np.sum(cluster_xyz * cluster_weights[:, None], axis=0)
        consensus_xyz /= np.linalg.norm(consensus_xyz)
        
        c_lat, c_lon = xyz_to_latlon(consensus_xyz)
        
        # Verify Country Alignment
        match_rg = rg.search([(c_lat, c_lon)], mode=1)[0]['cc']
        pred_cc = base_countries[i]
        
        if match_rg == pred_cc or peak_density >= 0.50:
            # TRUE SPATIAL CONSENSUS CONFIRMED!
            final_lats[i] = c_lat
            final_lons[i] = c_lon
            # Tighten radius based on consensus strength
            final_radii[i] = np.clip(25.0 / peak_density, 15.0, 200.0)
            consensus_overrides += 1

print("\n--- SPATIAL-CONSENSUS RANSAC STATS ---")
print(f"🔥 Confirmed Spatial Cluster Overrides: {consensus_overrides} / {len(df_base)} images")
print(f"🛡️ Untouched Baseline Predictions:    {len(df_base) - consensus_overrides} / {len(df_base)} images")

df_out = pd.DataFrame({
    'image_id': test_filenames,
    'pred_lat': final_lats,
    'pred_lon': final_lons,
    'pred_radius_km': final_radii
})

output_file = "submission_spatial_ransac.csv"
df_out.to_csv(output_file, index=False)
print(f"\n🚀 Wrote Spatial RANSAC submission -> {output_file}")