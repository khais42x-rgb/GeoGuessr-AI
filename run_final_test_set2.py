import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import open_clip
import reverse_geocoder as rg

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"⚡ Device: {device}")

# Path directly to the real photos
TEST_DIR = os.path.join('final_test_set', 'photo_pull')
if not os.path.exists(TEST_DIR):
    # Fallback search
    TEST_DIR = 'final_test_set'

print(f"📁 Processing Test Set 2 images from: '{TEST_DIR}'...")

# Get real images, ignore Mac metadata '._' files
filenames = sorted([
    f for f in os.listdir(TEST_DIR) 
    if not f.startswith('._') and not f.startswith('.') and os.path.isfile(os.path.join(TEST_DIR, f))
])

print(f"🎯 Total Test Set 2 images found: {len(filenames)}")

if len(filenames) == 0:
    raise RuntimeError(f"❌ No valid images found in {TEST_DIR}!")

ADAPTER_PATH = 'models/adapter_combined.pth'
COUNTRY_PATH = 'models/country_classifier_v2.pth'

def latlon_to_xyz(la, lo):
    lar, lor = np.radians(la), np.radians(lo)
    return np.stack([np.cos(lar)*np.cos(lor), np.cos(lar)*np.sin(lor), np.sin(lar)], axis=-1)

def xyz_to_latlon(xyz):
    xyz = xyz / np.clip(np.linalg.norm(xyz, axis=-1, keepdims=True), 1e-8, None)
    return np.degrees(np.arcsin(np.clip(xyz[..., 2], -1, 1))), np.degrees(np.arctan2(xyz[..., 1], xyz[..., 0]))

# 1. Load Country Classifier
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

# 2. Load Geo-Adapter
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

cell_coords = [(cell_latlon[i, 0], cell_latlon[i, 1]) for i in range(n_cells)]
cell_countries = [r['cc'] for r in rg.search(cell_coords, mode=1)]
cell_to_country_idx = [country_to_idx.get(c, country_to_idx.get('OTHER', -1)) for c in cell_countries]
cell_xyz_np = latlon_to_xyz(cell_latlon[:, 0], cell_latlon[:, 1]).astype(np.float32)

# 3. Extract Features
print("🧠 Extracting features with OpenAI CLIP ViT-L/14 (QuickGELU)...")
clip_model, _, clip_preprocess = open_clip.create_model_and_transforms('ViT-L-14-quickgelu', pretrained='openai')
clip_model = clip_model.to(device).eval()

class FolderDataset(Dataset):
    def __init__(self, filenames, base_dir, proc): 
        self.filenames = filenames
        self.base_dir = base_dir
        self.proc = proc
    def __len__(self): return len(self.filenames)
    def __getitem__(self, idx):
        try:
            p = os.path.join(self.base_dir, self.filenames[idx])
            img = Image.open(p).convert('RGB')
            return self.proc(img), idx, True
        except Exception:
            return torch.zeros(3, 224, 224), idx, False

loader = DataLoader(FolderDataset(filenames, TEST_DIR, clip_preprocess), batch_size=64, shuffle=False, num_workers=0)
test_feats = torch.zeros((len(filenames), 768), dtype=torch.float32)

with torch.no_grad():
    for pvs, idxs, valids in loader:
        pvs = pvs.to(device)
        f = clip_model.encode_image(pvs)
        f /= f.norm(dim=-1, keepdim=True)
        for i in range(len(idxs)):
            if valids[i]: test_feats[idxs[i].item()] = f[i].cpu()

test_feats_t = test_feats.to(device)

# 4. Generate Predictions for 3 Best Models
print("🔮 Generating predictions...")
with torch.no_grad():
    c_logits, pred_xyz, pred_log_r = adapter(test_feats_t)
    cnt_logits = country_model(test_feats_t)
    
    cell_probs = F.softmax(c_logits, dim=-1).cpu().numpy()
    cnt_probs = F.softmax(cnt_logits, dim=-1).cpu().numpy()
    pred_xyz = pred_xyz.cpu().numpy()
    radii = np.clip(np.expm1(pred_log_r.cpu().numpy()), 50.0, 5000.0)

weights = [
    (0.70, "submission_final_w0.70.csv"),
    (0.50, "submission_final_w0.50.csv"),
    (0.72, "submission_final_w0.72.csv"),
]

ALPHA = 0.75
TOP_K = 10

for weight, out_csv in weights:
    final_lats, final_lons = [], []
    for i in range(len(filenames)):
        c_p = cell_probs[i].copy()
        cnt_p = cnt_probs[i]
        
        cell_country_priors = np.array([
            cnt_p[cell_to_country_idx[c]] if cell_to_country_idx[c] >= 0 else 0.0 
            for c in range(n_cells)
        ])
        reweighted = c_p * (cell_country_priors ** weight)
        reweighted /= (reweighted.sum() + 1e-12)
            
        top_k_idx = np.argsort(reweighted)[-TOP_K:]
        top_k_p = reweighted[top_k_idx]
        top_k_p /= top_k_p.sum()
        
        top_k_centers = cell_xyz_np[top_k_idx]
        cell_vec = np.sum(top_k_centers * top_k_p[:, None], axis=0)
        cell_vec /= np.linalg.norm(cell_vec)
        
        final_xyz = ALPHA * cell_vec + (1.0 - ALPHA) * pred_xyz[i]
        final_xyz /= np.linalg.norm(final_xyz)
        
        la, lo = xyz_to_latlon(final_xyz)
        final_lats.append(la)
        final_lons.append(lo)

    df_out = pd.DataFrame({
        'image_id': filenames,
        'pred_lat': final_lats,
        'pred_lon': final_lons,
        'pred_radius_km': radii
    })
    df_out.to_csv(out_csv, index=False)
    print(f"✅ SUCCESS! Wrote: {out_csv} ({len(df_out)} rows)")

print("\n🎉 ALL DONE! Upload these 3 CSV files to Kaggle Test Set 2 now!")