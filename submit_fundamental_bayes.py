import os
import csv
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from geoclip import GeoCLIP
import reverse_geocoder as rg

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"⚡ Device: {device}")

# Directories & Model Paths
TEST_DIR     = 'test_images_sampled' if os.path.exists('test_images_sampled') else ('test_images' if os.path.exists('test_images') else 'test')
ADAPTER_PATH = 'models/adapter_combined.pth'
COUNTRY_PATH = 'models/country_classifier_v2.pth'
BASELINE_CSV  = 'submission_country_prior_v2_w0.7.csv'

df_base = pd.read_csv(BASELINE_CSV)
test_filenames = df_base['image_id'].values

def latlon_to_xyz(lat, lon):
    lat_r, lon_r = np.radians(lat), np.radians(lon)
    return np.stack([np.cos(lat_r)*np.cos(lon_r), np.cos(lat_r)*np.sin(lon_r), np.sin(lat_r)], axis=-1)

def xyz_to_latlon(xyz):
    xyz = xyz / np.clip(np.linalg.norm(xyz, axis=-1, keepdims=True), 1e-8, None)
    return np.degrees(np.arcsin(np.clip(xyz[..., 2], -1, 1))), np.degrees(np.arctan2(xyz[..., 1], xyz[..., 0]))

def haversine_dist_km(xyz1, xyz2):
    dot = np.clip(np.sum(xyz1 * xyz2, axis=-1), -1.0, 1.0)
    angles = np.arccos(dot)
    return 6371.0 * angles

# 1. LOAD COUNTRY CLASSIFIER
cc = torch.load(COUNTRY_PATH, map_location=device, weights_only=False)
country_list = cc['country_list']
country_to_idx = {c: i for i, c in enumerate(country_list)}

class CountryClassifierV2(nn.Module):
    def __init__(self, in_dim=768, num_classes=len(country_list)):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim), nn.Dropout(0.2),
            nn.Linear(in_dim, 768), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(768, 384), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(384, num_classes)
        )
    def forward(self, x): return self.net(x)

country_model = CountryClassifierV2(768, cc['n_classes'])
country_model.load_state_dict(cc['model_state_dict'])
country_model.to(device).eval()

# 2. LOAD ADAPTER
ac = torch.load(ADAPTER_PATH, map_location=device, weights_only=False)
n_cells = ac['n_cells']
cell_latlon = ac['cell_latlon']

class AdapterV2(nn.Module):
    def __init__(self, feat_dim=768, n_cells=75, dropout=0.4):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.LayerNorm(feat_dim), nn.Dropout(dropout),
            nn.Linear(feat_dim, 384), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(384, 192), nn.GELU(), nn.Dropout(dropout * 0.5),
        )
        self.cell_head = nn.Linear(192, n_cells)
        self.xyz_head = nn.Sequential(nn.Linear(192, 48), nn.GELU(), nn.Linear(48, 3))
        self.conf_head = nn.Sequential(nn.Linear(192, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, feats):
        h = self.trunk(feats)
        return self.cell_head(h), F.normalize(self.xyz_head(h), dim=-1, eps=1e-8), self.conf_head(h).squeeze(-1)

adapter = AdapterV2(768, n_cells, ac.get('dropout', 0.4))
adapter.load_state_dict(ac['model_state_dict'])
adapter.to(device).eval()

# Cell Mappings
cell_coords = [(cell_latlon[i, 0], cell_latlon[i, 1]) for i in range(n_cells)]
cell_countries = [r['cc'] for r in rg.search(cell_coords, mode=1)]
cell_to_country_idx = [country_to_idx.get(c, country_to_idx.get('OTHER', -1)) for c in cell_countries]
cell_to_country_idx_t = torch.tensor(cell_to_country_idx, device=device)

cell_xyz_np = latlon_to_xyz(cell_latlon[:, 0], cell_latlon[:, 1]).astype(np.float32)

# 3. EXTRACT FEATURES
print("🧠 Extracting Features...")
full = GeoCLIP().to(device).eval()
img_encoder = full.image_encoder
processor = img_encoder.image_processor

class SimpleDataset(Dataset):
    def __init__(self, fnames, img_dir, proc): self.fnames = fnames; self.img_dir = img_dir; self.proc = proc
    def __len__(self): return len(self.fnames)
    def __getitem__(self, idx):
        try:
            img = Image.open(os.path.join(self.img_dir, self.fnames[idx])).convert('RGB')
            return self.proc(images=img, return_tensors="pt")["pixel_values"].squeeze(0), idx, True
        except: return torch.zeros(3, 224, 224), idx, False

loader = DataLoader(SimpleDataset(test_filenames, TEST_DIR, processor), batch_size=32, shuffle=False)
test_feats = torch.zeros((len(test_filenames), 768), dtype=torch.float32)

with torch.no_grad():
    for pvs, idxs, valids in loader:
        pvs = pvs.to(device)
        f = img_encoder(pvs)
        f = F.normalize(f, p=2, dim=-1)
        for i in range(len(idxs)):
            if valids[i]: test_feats[idxs[i].item()] = f[i].cpu()

test_feats_t = test_feats.to(device)

# 4. BAYESIAN FUSION & ENTROPY INFERENCE
print("🔮 Running Logit-Space Bayesian Fusion & Entropy Calibration...")

BETA = 0.85          # Logit-space country weight (Exact Naive Bayes)
ALPHA = 0.75         # Spatial blend
MAX_CLUSTER_DIST = 3000.0  # Discard cells >3000km from primary mode (prevents Pacific Ocean averaging)

with torch.no_grad():
    cell_logits, pred_xyz, pred_log_r = adapter(test_feats_t)
    country_logits = country_model(test_feats_t)
    
    # Map country logits onto corresponding cells
    valid_mask = (cell_to_country_idx_t >= 0)
    mapped_country_logits = country_logits[:, cell_to_country_idx_t.clamp(min=0)]
    mapped_country_logits = mapped_country_logits * valid_mask.float().unsqueeze(0)
    
    # 1. FIX 2: Exact Logit-Space Naive Bayes
    combined_logits = cell_logits + BETA * mapped_country_logits
    combined_probs = F.softmax(combined_logits, dim=-1).cpu().numpy()
    pred_xyz = pred_xyz.cpu().numpy()
    base_radii = np.expm1(pred_log_r.cpu().numpy())

N = len(test_filenames)
final_lats, final_lons, final_radii = [], [], []

for i in range(N):
    p = combined_probs[i]
    
    # 2. FIX 3: Shannon Entropy Calculation
    entropy = -np.sum(p * np.log(p + 1e-12))
    
    # Dynamic Radius Scaling based on Entropy
    if entropy < 1.2:
        # Sharp certainty -> shrink radius to collect maximum Kaggle calibration/country bonus
        r_scale = 0.75 + 0.15 * (entropy / 1.2)
    elif entropy > 2.2:
        # High uncertainty -> widen radius to shield against tight-and-wrong penalty
        r_scale = 1.0 + 0.30 * ((entropy - 2.2) / 2.0)
    else:
        r_scale = 1.0
        
    calibrated_r = np.clip(base_radii[i] * r_scale, 40.0, 5000.0)
    
    # 3. FIX 1: Dominant Spatial Cluster Filter (Prevents Pacific Ocean Averaging)
    top10_idx = np.argsort(p)[-10:][::-1]
    top1_center = cell_xyz_np[top10_idx[0]]
    
    # Keep only cells within 3,000 km of the top-1 predicted cell
    valid_top_idx = []
    for c_idx in top10_idx:
        dist = haversine_dist_km(top1_center, cell_xyz_np[c_idx])
        if dist <= MAX_CLUSTER_DIST:
            valid_top_idx.append(c_idx)
            
    valid_top_idx = np.array(valid_top_idx)
    top_p = p[valid_top_idx]
    top_p /= top_p.sum()
    
    # Vector average of spatial cluster
    cluster_centers = cell_xyz_np[valid_top_idx]
    cell_xyz_vec = np.sum(cluster_centers * top_p[:, None], axis=0)
    cell_xyz_vec /= np.linalg.norm(cell_xyz_vec)
    
    # Blend with direct xyz regression
    final_xyz = ALPHA * cell_xyz_vec + (1.0 - ALPHA) * pred_xyz[i]
    final_xyz /= np.linalg.norm(final_xyz)
    
    la, lo = xyz_to_latlon(final_xyz)
    
    final_lats.append(la)
    final_lons.append(lo)
    final_radii.append(calibrated_r)

output_file = "submission_fundamental_bayes.csv"
df_out = pd.DataFrame({
    'image_id': test_filenames,
    'pred_lat': final_lats,
    'pred_lon': final_lons,
    'pred_radius_km': final_radii
})
df_out.to_csv(output_file, index=False)
print(f"\n🚀 Wrote mathematically bulletproof submission -> {output_file}")