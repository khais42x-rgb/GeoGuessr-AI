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
print(f"Loaded baseline: {len(df_base)} rows")

base_coords = list(zip(df_base['pred_lat'].values, df_base['pred_lon'].values))
base_rg = rg.search(base_coords, mode=1)
base_countries = [r['cc'] for r in base_rg]

# 2. LOAD DATABASE FEATURES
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

print(f"🧠 Database Size: {db_feats.shape[0]:,} images | Feature Dim: {db_feats.shape[1]}")

db_feats_t = torch.from_numpy(db_feats).to(device)

# 3. EXTRACT TEST EMBEDDINGS
test_dir = 'test_images_sampled' if os.path.exists('test_images_sampled') else ('test_images' if os.path.exists('test_images') else 'test')

print("🧠 Loading GeoCLIP Image Encoder...")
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
test_embeds = torch.zeros((len(df_base), db_feats.shape[1]), dtype=torch.float32)

with torch.no_grad():
    for pvs, idxs, valids in loader:
        pvs = pvs.to(device)
        
        # Get raw CLIP output and project to match db feature dim
        out = img_encoder.CLIP.get_image_features(pixel_values=pvs)
        if hasattr(out, 'image_embeds') and out.image_embeds is not None:
            f = out.image_embeds
        elif hasattr(out, 'pooler_output') and out.pooler_output is not None:
            f = out.pooler_output
        else:
            f = out
            
        if hasattr(img_encoder, 'mlp') and f.shape[-1] != db_feats.shape[1]:
            f = img_encoder.mlp(f)
            
        f = F.normalize(f, p=2, dim=-1)
        
        for i in range(len(idxs)):
            if valids[i]: 
                idx_val = idxs[i].item()
                test_embeds[idx_val] = f[i].cpu()

test_embeds_t = test_embeds.to(device)

# 4. MEAN-CENTERING (ANISOTROPY REMOVAL)
print("⚡ Applying Mean-Centering...")
mean_vector = torch.mean(db_feats_t, dim=0, keepdim=True)
db_centered = F.normalize(db_feats_t - mean_vector, p=2, dim=-1)
test_centered = F.normalize(test_embeds_t - mean_vector, p=2, dim=-1)

# 5. TOP-2 NEAREST NEIGHBORS (FOR MARGIN GAP TEST)
print("🔮 Computing Top-2 Neighbors & Margin Test...")
sim_matrix = torch.matmul(test_centered, db_centered.T)
top2_sims, top2_indices = torch.topk(sim_matrix, k=2, dim=-1)

top2_sims = top2_sims.cpu().numpy()
top2_indices = top2_indices.cpu().numpy()

# 6. REVERSE GEOCODE TOP MATCHES
top1_indices = top2_indices[:, 0]
top1_coords = list(zip(db_lats[top1_indices], db_lons[top1_indices]))
match_rg = rg.search(top1_coords, mode=1)
match_countries = [r['cc'] for r in match_rg]

# 7. STRICT FILTERING
final_lats = df_base['pred_lat'].values.copy()
final_lons = df_base['pred_lon'].values.copy()
final_radii = df_base['pred_radius_km'].values.copy()

true_matches = 0
MARGIN_THRESHOLD = 0.12  # Top-1 similarity must beat Top-2 by at least 0.12
SIM_THRESHOLD = 0.55

for i in range(len(df_base)):
    sim1 = top2_sims[i, 0]
    sim2 = top2_sims[i, 1]
    margin = sim1 - sim2
    
    idx = top1_indices[i]
    pred_cc = base_countries[i]
    match_cc = match_countries[i]
    
    # REQUIREMENT: High Similarity + Large Margin Gap + Same Country
    if sim1 >= SIM_THRESHOLD and margin >= MARGIN_THRESHOLD and pred_cc == match_cc:
        final_lats[i] = db_lats[idx]
        final_lons[i] = db_lons[idx]
        final_radii[i] = 10.0  # Safe tight radius
        true_matches += 1

print("\n--- FILTERED REAL RETRIEVAL STATS ---")
print(f"🎯 CONFIRMED Genuine Matches (Margin >= {MARGIN_THRESHOLD}, Sim >= {SIM_THRESHOLD}, Same Country): {true_matches} / {len(df_base)} images")
print(f"🛡️ Untouched Safe Baseline Predictions:                  {len(df_base) - true_matches} / {len(df_base)} images")

df_out = pd.DataFrame({
    'image_id': test_filenames,
    'pred_lat': final_lats,
    'pred_lon': final_lons,
    'pred_radius_km': final_radii
})

output_file = "submission_retrieval_filtered.csv"
df_out.to_csv(output_file, index=False)
print(f"\n🚀 Wrote file: {output_file}")