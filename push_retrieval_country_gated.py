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

# 1. LOAD BASELINE PREDICTIONS (w=0.7)
baseline_csv = "submission_country_prior_v2_w0.7.csv"
df_base = pd.read_csv(baseline_csv)
print(f"Loaded baseline: {len(df_base)} predictions")

# Reverse geocode baseline predictions to get predicted countries
base_coords = list(zip(df_base['pred_lat'].values, df_base['pred_lon'].values))
base_rg = rg.search(base_coords, mode=1)
base_countries = [r['cc'] for r in base_rg]

# 2. LOAD DATABASE FEATURES & COORDINATES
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

# 5. COUNTRY-GATED OVERLAY
final_lats = df_base['pred_lat'].values.copy()
final_lons = df_base['pred_lon'].values.copy()
final_radii = df_base['pred_radius_km'].values.copy()

confirmed_snaps = 0
rejected_cross_country = 0

# Reverse geocode top matched database coordinates
top_matches_coords = list(zip(db_lats[best_indices], db_lons[best_indices]))
match_rg = rg.search(top_matches_coords, mode=1)
match_countries = [r['cc'] for r in match_rg]

for i in range(len(df_base)):
    sim = max_sims[i]
    idx = best_indices[i]
    m_lat, m_lon = db_lats[idx], db_lons[idx]
    
    pred_cc = base_countries[i]
    match_cc = match_countries[i]
    
    if sim >= 0.90:
        if pred_cc == match_cc:
            # SAME COUNTRY + HIGH SIMILARITY = CONFIRMED MATCH!
            final_lats[i] = m_lat
            final_lons[i] = m_lon
            final_radii[i] = 15.0  # Tight radius for maximum score
            confirmed_snaps += 1
        else:
            # High similarity but different country -> REJECT SNAP to stay safe!
            rejected_cross_country += 1

print("\n--- COUNTRY-GATED RETRIEVAL STATS ---")
print(f"✅ Confirmed Same-Country Snaps (Sim >= 0.90) [Radius = 15 km]: {confirmed_snaps} images")
print(f"🛡️ Rejected Cross-Country False Matches:                        {rejected_cross_country} images")
print(f"Unmodified Original Predictions:                               {len(df_base) - confirmed_snaps} images")

df_out = pd.DataFrame({
    'image_id': test_filenames,
    'pred_lat': final_lats,
    'pred_lon': final_lons,
    'pred_radius_km': final_radii
})

output_file = "submission_retrieval_country_gated.csv"
df_out.to_csv(output_file, index=False)
print(f"\n🏆 Wrote BULLETPROOF submission: {output_file}")