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

# 1. LOAD BEST BASELINE PREDICTIONS (w=0.7)
baseline_csv = "submission_country_prior_v2_w0.7.csv"
if not os.path.exists(baseline_csv):
    raise FileNotFoundError(f"Missing {baseline_csv}!")

df_base = pd.read_csv(baseline_csv)
print(f"Loaded baseline predictions: {len(df_base)} rows")

# 2. LOAD DATABASE FEATURES (Train 19k + External 250k = 269k)
db_features_list, db_lats_list, db_lons_list = [], [], []

print("📂 Loading cached dataset features...")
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

print(f"🧠 Database Size: {db_feats.shape[0]:,} images")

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
        for i, idx in enumerate(idxs):
            if valids[i]: test_embeds[idx] = f[i].cpu()

# 4. ANISOTROPY REMOVAL (MEAN-CENTERING)
print("\n⚡ Applying Mean-Centering (Anisotropy Removal)...")
db_feats_t = torch.from_numpy(db_feats).to(device)
test_embeds_t = test_embeds.to(device)

# Compute global feature mean
mean_vector = torch.mean(db_feats_t, dim=0, keepdim=True)

# Subtract mean and re-normalize onto unit sphere
db_centered = F.normalize(db_feats_t - mean_vector, p=2, dim=-1)
test_centered = F.normalize(test_embeds_t - mean_vector, p=2, dim=-1)

# 5. FAST GPU MATRIX MULTIPLICATION
print("🔮 Computing True Centered Similarities...")
sim_matrix = torch.matmul(test_centered, db_centered.T)
max_sims, best_indices = torch.max(sim_matrix, dim=-1)

max_sims = max_sims.cpu().numpy()
best_indices = best_indices.cpu().numpy()

# 6. HIGH-PRECISION OVERLAY
final_lats = df_base['pred_lat'].values.copy()
final_lons = df_base['pred_lon'].values.copy()
final_radii = df_base['pred_radius_km'].values.copy()

tier1_count = 0  # Centered Sim >= 0.60 (Exact match)
tier2_count = 0  # Centered Sim >= 0.45 (High confidence)

for i in range(len(df_base)):
    sim = max_sims[i]
    idx = best_indices[i]
    
    if sim >= 0.60:
        # TIER 1: True Exact Sequence / Panorama Match -> Max Score Snap
        final_lats[i] = db_lats[idx]
        final_lons[i] = db_lons[idx]
        final_radii[i] = 5.0
        tier1_count += 1
    elif sim >= 0.45:
        # TIER 2: Confirmed Same Area Match
        final_lats[i] = db_lats[idx]
        final_lons[i] = db_lons[idx]
        final_radii[i] = 20.0
        tier2_count += 1
    # Below 0.45 = Keep 100% original w=0.7 baseline prediction (Zero risk!)

print("\n--- MEAN-CENTERED RETRIEVAL STATS ---")
print(f"🔥 Tier 1 Exact Matches (Sim >= 0.60) [Radius = 5 km]:  {tier1_count} images")
print(f"🎯 Tier 2 Area Matches  (Sim >= 0.45) [Radius = 20 km]: {tier2_count} images")
print(f"🛡️ Untouched Baseline Predictions:                    {len(df_base) - (tier1_count + tier2_count)} / {len(df_base)} images")

df_out = pd.DataFrame({
    'image_id': test_filenames,
    'pred_lat': final_lats,
    'pred_lon': final_lons,
    'pred_radius_km': final_radii
})

output_file = "submission_mean_centered_boost.csv"
df_out.to_csv(output_file, index=False)
print(f"\n🚀 Wrote file: {output_file}")