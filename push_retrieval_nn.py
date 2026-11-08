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

# 1. LOAD BEST BASELINE SUBMISSION (w=0.7)
baseline_csv = "submission_country_prior_v2_w0.7.csv"
if not os.path.exists(baseline_csv):
    raise FileNotFoundError(f"Missing {baseline_csv}! Ensure it is in the current directory.")

df_base = pd.read_csv(baseline_csv)
print(f"Loaded baseline predictions: {len(df_base)} rows")

# 2. LOAD DATABASE FEATURES & COORDINATES (Train 19k + External 250k)
db_features_list = []
db_lats_list = []
db_lons_list = []

print("📂 Loading cached dataset features...")

# Load Train Features
if os.path.exists("models/geoclip_train_features.npz") or os.path.exists("geoclip_train_features.npz"):
    path = "models/geoclip_train_features.npz" if os.path.exists("models/geoclip_train_features.npz") else "geoclip_train_features.npz"
    data = np.load(path)
    feats = data['features'] if 'features' in data else data['embeddings']
    lats = data['lats'] if 'lats' in data else data['latitudes']
    lons = data['lons'] if 'lons' in data else data['longitudes']
    db_features_list.append(feats)
    db_lats_list.append(lats)
    db_lons_list.append(lons)
    print(f"  ✓ Loaded Train DB: {len(feats)} images")

# Load External Features
if os.path.exists("models/openclip_external_features.npz") or os.path.exists("openclip_external_features.npz"):
    path = "models/openclip_external_features.npz" if os.path.exists("models/openclip_external_features.npz") else "openclip_external_features.npz"
    data = np.load(path)
    feats = data['features'] if 'features' in data else data['embeddings']
    lats = data['lats'] if 'lats' in data else data['latitudes']
    lons = data['lons'] if 'lons' in data else data['longitudes']
    db_features_list.append(feats)
    db_lats_list.append(lats)
    db_lons_list.append(lons)
    print(f"  ✓ Loaded External DB: {len(feats)} images")

if len(db_features_list) == 0:
    raise RuntimeError("No .npz database files found! Ensure feature files exist.")

db_feats = np.concatenate(db_features_list, axis=0).astype(np.float32)
db_lats = np.concatenate(db_lats_list, axis=0).astype(np.float32)
db_lons = np.concatenate(db_lons_list, axis=0).astype(np.float32)

print(f"🧠 Total Database Size: {db_feats.shape[0]:,} images")

# Transfer database features to GPU and normalize
db_feats_t = torch.from_numpy(db_feats).to(device)
db_feats_t = F.normalize(db_feats_t, p=2, dim=-1)

# 3. EXTRACT TEST EMBEDDINGS
test_dir = 'test_images_sampled' if os.path.exists('test_images_sampled') else ('test_images' if os.path.exists('test_images') else 'test')
print(f"📁 Extracting test embeddings from: {test_dir}")

full = GeoCLIP()
processor = full.image_encoder.image_processor
clip_model = full.image_encoder.CLIP.to(device).eval()
del full
torch.cuda.empty_cache()

test_filenames = df_base['image_id'].values

class SimpleTestDataset(Dataset):
    def __init__(self, fnames, img_dir, proc):
        self.fnames = fnames
        self.img_dir = img_dir
        self.proc = proc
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
    if torch.is_tensor(out):
        return out
    if hasattr(out, 'image_embeds') and out.image_embeds is not None:
        return out.image_embeds
    if hasattr(out, 'image_features') and out.image_features is not None:
        return out.image_features
    if hasattr(out, 'pooler_output') and out.pooler_output is not None:
        return out.pooler_output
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
            if valids[i]:
                test_embeds[idx] = f[i].cpu()

test_embeds_t = test_embeds.to(device)

# 4. GPU NEAREST NEIGHBOR MATRIX MULTIPLICATION
print("🔮 Computing Nearest Neighbors across 269k images on GPU...")

sim_matrix = torch.matmul(test_embeds_t, db_feats_t.T)
max_sims, best_indices = torch.max(sim_matrix, dim=-1)

max_sims = max_sims.cpu().numpy()
best_indices = best_indices.cpu().numpy()

# 5. GATED OVERLAY & CALIBRATION
final_lats = df_base['pred_lat'].values.copy()
final_lons = df_base['pred_lon'].values.copy()
final_radii = df_base['pred_radius_km'].values.copy()

overrides_tier1 = 0 # Sim >= 0.88
overrides_tier2 = 0 # Sim 0.82-0.88
overrides_tier3 = 0 # Sim 0.75-0.82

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
    
    if sim >= 0.88:
        # Tier 1: Exact Duplicate Panorama -> Direct Snap, Extremely Tight Radius
        final_lats[i] = match_lat
        final_lons[i] = match_lon
        final_radii[i] = 5.0
        overrides_tier1 += 1
    elif sim >= 0.82:
        # Tier 2: Very High Similarity Match -> Direct Snap, Tight Radius
        final_lats[i] = match_lat
        final_lons[i] = match_lon
        final_radii[i] = 25.0
        overrides_tier2 += 1
    elif sim >= 0.75:
        # Tier 3: Moderate Match -> Vector Blend
        xyz_base = latlon_to_xyz(final_lats[i], final_lons[i])
        xyz_match = latlon_to_xyz(match_lat, match_lon)
        xyz_blend = 0.60 * xyz_match + 0.40 * xyz_base
        b_lat, b_lon = xyz_to_latlon(xyz_blend)
        
        final_lats[i] = b_lat
        final_lons[i] = b_lon
        final_radii[i] = 100.0
        overrides_tier3 += 1

print("\n--- RETRIEVAL OVERLAY STATS ---")
print(f"Tier 1 Hits (Sim >= 0.88) [Radius = 5 km]:   {overrides_tier1} images")
print(f"Tier 2 Hits (Sim >= 0.82) [Radius = 25 km]:  {overrides_tier2} images")
print(f"Tier 3 Hits (Sim >= 0.75) [Radius = 100 km]: {overrides_tier3} images")
print(f"Total Modified: {overrides_tier1 + overrides_tier2 + overrides_tier3} / {len(df_base)} images")

df_out = pd.DataFrame({
    'image_id': test_filenames,
    'pred_lat': final_lats,
    'pred_lon': final_lons,
    'pred_radius_km': final_radii
})

output_file = "submission_retrieval_boost.csv"
df_out.to_csv(output_file, index=False)
print(f"\n🚀 Wrote final retrieval boosted submission: {output_file}")