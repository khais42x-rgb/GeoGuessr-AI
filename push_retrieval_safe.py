import os
import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from geoclip import GeoCLIP

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"⚡ Device: {device}")

# 1. LOAD BASELINE
baseline_csv = "submission_country_prior_v2_w0.7.csv"
df_base = pd.read_csv(baseline_csv)

# 2. LOAD DATABASE
db_features_list, db_lats_list, db_lons_list = [], [], []

path_train = "models/geoclip_train_features.npz" if os.path.exists("models/geoclip_train_features.npz") else "geoclip_train_features.npz"
data_tr = np.load(path_train)
db_features_list.append(data_tr['features'] if 'features' in data_tr else data_tr['embeddings'])
db_lats_list.append(data_tr['lats'] if 'lats' in data_tr else data_tr['latitudes'])
db_lons_list.append(data_tr['lons'] if 'lons' in data_tr else data_tr['longitudes'])

path_ext = "models/openclip_external_features.npz" if os.path.exists("models/openclip_external_features.npz") else "openclip_external_features.npz"
data_ex = np.load(path_ext)
db_features_list.append(data_ex['features'] if 'features' in data_ex else data_ex['embeddings'])
db_lats_list.append(data_ex['lats'] if 'lats' in data_ex else data_ex['latitudes'])
db_lons_list.append(data_ex['lons'] if 'lons' in data_ex else data_ex['longitudes'])

db_feats = np.concatenate(db_features_list, axis=0).astype(np.float32)
db_lats = np.concatenate(db_lats_list, axis=0).astype(np.float32)
db_lons = np.concatenate(db_lons_list, axis=0).astype(np.float32)

db_feats_t = torch.from_numpy(db_feats).to(device)
db_feats_t = F.normalize(db_feats_t, p=2, dim=-1)

# 3. EXTRACT TEST EMBEDDINGS
test_dir = 'test_images_sampled' if os.path.exists('test_images_sampled') else ('test_images' if os.path.exists('test_images') else 'test')

full = GeoCLIP()
processor = full.image_encoder.image_processor
clip_model = full.image_encoder.CLIP.to(device).eval()
del full
torch.cuda.empty_cache()

test_filenames = df_base['image_id'].values

class SimpleTestDataset(Dataset):
    def __init__(self, fnames, img_dir, proc):
        self.fnames = fnames; self.img_dir = img_dir; self.proc = proc
    def __len__(self): return len(self.fnames)
    def __getitem__(self, idx):
        fname = self.fnames[idx]
        try:
            img = Image.open(os.path.join(self.img_dir, fname)).convert('RGB')
            pv = self.proc(images=img, return_tensors="pt")["pixel_values"].squeeze(0)
            return pv, idx, True
        except:
            return torch.zeros(3, 224, 224), idx, False

def extract_tensor(out):
    if torch.is_tensor(out): return out
    if hasattr(out, 'image_embeds') and out.image_embeds is not None: return out.image_embeds
    if hasattr(out, 'image_features') and out.image_features is not None: return out.image_features
    if hasattr(out, 'pooler_output') and out.pooler_output is not None: return out.pooler_output
    return out[0]

loader = DataLoader(SimpleTestDataset(test_filenames, test_dir, processor), batch_size=64, shuffle=False)
test_embeds = torch.zeros((len(df_base), 768), dtype=torch.float32)

with torch.no_grad():
    for pvs, idxs, valids in loader:
        pvs = pvs.to(device)
        out = clip_model.get_image_features(pixel_values=pvs)
        f = extract_tensor(out)
        f = F.normalize(f, p=2, dim=-1)
        for i, idx in enumerate(idxs):
            if valids[i]: test_embeds[idx] = f[i].cpu()

test_embeds_t = test_embeds.to(device)

# 4. GPU NEAREST NEIGHBOR MATRIX MULTIPLICATION
sim_matrix = torch.matmul(test_embeds_t, db_feats_t.T)
max_sims, best_indices = torch.max(sim_matrix, dim=-1)

max_sims = max_sims.cpu().numpy()
best_indices = best_indices.cpu().numpy()

# 5. HIGH-PRECISION STRICT OVERLAY
final_lats = df_base['pred_lat'].values.copy()
final_lons = df_base['pred_lon'].values.copy()
final_radii = df_base['pred_radius_km'].values.copy()

tier1_count = 0  # Sim >= 0.95
tier2_count = 0  # Sim 0.91 - 0.95
tier3_count = 0  # Sim 0.87 - 0.91

def latlon_to_xyz(la, lo):
    lar, lor = np.radians(la), np.radians(lo)
    return np.stack([np.cos(lar)*np.cos(lor), np.cos(lar)*np.sin(lor), np.sin(lar)], axis=-1)

def xyz_to_latlon(xyz):
    xyz = xyz / np.maximum(np.linalg.norm(xyz, axis=-1, keepdims=True), 1e-8)
    return np.degrees(np.arcsin(np.clip(xyz[..., 2], -1, 1))), np.degrees(np.arctan2(xyz[..., 1], xyz[..., 0]))

for i in range(len(df_base)):
    sim = max_sims[i]
    idx = best_indices[i]
    match_lat = db_lats[idx]
    match_lon = db_lons[idx]
    
    if sim >= 0.95:
        # True Duplicate/Near Duplicate Panorama
        final_lats[i] = match_lat
        final_lons[i] = match_lon
        final_radii[i] = 10.0
        tier1_count += 1
    elif sim >= 0.91:
        # High Confidence Landmark Match
        final_lats[i] = match_lat
        final_lons[i] = match_lon
        final_radii[i] = 50.0
        tier2_count += 1
    elif sim >= 0.87:
        # Moderate Visual Match -> Subtle blend, keep original radius
        xyz_base = latlon_to_xyz(final_lats[i], final_lons[i])
        xyz_match = latlon_to_xyz(match_lat, match_lon)
        xyz_blend = 0.25 * xyz_match + 0.75 * xyz_base
        b_lat, b_lon = xyz_to_latlon(xyz_blend)
        final_lats[i] = b_lat
        final_lons[i] = b_lon
        tier3_count += 1

print("\n--- SAFE RETRIEVAL OVERLAY STATS ---")
print(f"Tier 1 Exact Matches (Sim >= 0.95) [Radius = 10 km]: {tier1_count} images")
print(f"Tier 2 High Matches  (Sim >= 0.91) [Radius = 50 km]: {tier2_count} images")
print(f"Tier 3 Mild Blends   (Sim >= 0.87) [Keep Radius]:    {tier3_count} images")
print(f"Total Modest Modifies: {tier1_count + tier2_count + tier3_count} / {len(df_base)} images")

df_out = pd.DataFrame({
    'image_id': test_filenames,
    'pred_lat': final_lats,
    'pred_lon': final_lons,
    'pred_radius_km': final_radii
})

output_file = "submission_retrieval_safe.csv"
df_out.to_csv(output_file, index=False)
print(f"\n✅ Wrote SAFE retrieval submission: {output_file}")