"""
submit_ultimate_prior.py - The TTA + Sharpened Country Prior Pipeline
Runs in ~90 seconds on GPU. Generates 3 leaderboard-crushing candidates.
"""

import os
import csv
import time
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from geoclip import GeoCLIP
import reverse_geocoder as rg


TEST_DIR     = 'test_images_sampled'
ADAPTER_PATH = 'models/adapter_combined.pth'
COUNTRY_PATH = 'models/country_classifier_v2.pth'
BATCH_SIZE   = 32

EARTH_RADIUS_KM = 6371.0


def latlon_to_xyz_np(lat, lon):
    lat_r = np.radians(lat); lon_r = np.radians(lon)
    return np.stack([
        np.cos(lat_r) * np.cos(lon_r),
        np.cos(lat_r) * np.sin(lon_r),
        np.sin(lat_r)
    ], axis=-1)


def xyz_to_latlon(xyz):
    xyz = xyz / np.clip(np.linalg.norm(xyz, axis=-1, keepdims=True), 1e-8, None)
    return (
        np.degrees(np.arcsin(np.clip(xyz[..., 2], -1, 1))),
        np.degrees(np.arctan2(xyz[..., 1], xyz[..., 0]))
    )


class AdapterV2(nn.Module):
    def __init__(self, feat_dim=768, n_cells=75, dropout=0.4):
        super().__init__()
        self.n_cells = n_cells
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
        return (
            self.cell_head(h),
            F.normalize(self.xyz_head(h), dim=-1, eps=1e-8),
            self.conf_head(h).squeeze(-1)
        )


class CountryClassifierV2(nn.Module):
    def __init__(self, feat_dim=768, n_countries=100, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(feat_dim), nn.Dropout(dropout),
            nn.Linear(feat_dim, 768), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(768, 384), nn.GELU(), nn.Dropout(dropout * 0.5),
            nn.Linear(384, n_countries),
        )
    def forward(self, x):
        return self.net(x)


class TestDataset(Dataset):
    def __init__(self, filenames, img_dir, processor):
        self.filenames = filenames
        self.img_dir = img_dir
        self.processor = processor

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        fname = self.filenames[idx]
        try:
            image = Image.open(os.path.join(self.img_dir, fname)).convert('RGB')
            pv = self.processor(images=image, return_tensors="pt")["pixel_values"].squeeze(0)
            return pv, fname, True
        except Exception:
            return torch.zeros(3, 224, 224), fname, False


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"⚡ Device: {device}")

    # Load Adapter
    ac = torch.load(ADAPTER_PATH, map_location=device, weights_only=False)
    n_cells = ac['n_cells']
    cell_latlon = ac['cell_latlon']
    adapter = AdapterV2(768, n_cells, ac.get('dropout', 0.4))
    adapter.load_state_dict(ac['model_state_dict'])
    adapter.to(device).eval()

    # Load Country Classifier
    cc = torch.load(COUNTRY_PATH, map_location=device, weights_only=False)
    country_list = cc['country_list']
    country_to_idx = {c: i for i, c in enumerate(country_list)}
    country_model = CountryClassifierV2(768, cc['n_classes'], cc['dropout'])
    country_model.load_state_dict(cc['model_state_dict'])
    country_model.to(device).eval()

    # Map Cells to Countries
    cell_coords = [(cell_latlon[i, 0], cell_latlon[i, 1]) for i in range(n_cells)]
    cell_countries = [r['cc'] for r in rg.search(cell_coords, mode=1)]
    cell_to_country_idx = [country_to_idx.get(c, country_to_idx.get('OTHER', -1)) for c in cell_countries]
    cell_to_country_idx_t = torch.tensor(cell_to_country_idx, device=device)

    cell_xyz_np = latlon_to_xyz_np(cell_latlon[:, 0], cell_latlon[:, 1]).astype(np.float32)
    cell_xyz_t = torch.from_numpy(cell_xyz_np).to(device)

    # Load CLIP
    print("🧠 Loading CLIP with TTA Support...")
    full = GeoCLIP()
    processor = full.image_encoder.image_processor
    clip_model = full.image_encoder.CLIP.to(device).eval()
    del full
    torch.cuda.empty_cache()

    filenames = sorted([f for f in os.listdir(TEST_DIR) if f.lower().endswith('.jpg')])
    dataset = TestDataset(filenames, TEST_DIR, processor)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)

    all_cell_probs = []
    all_country_probs = []
    all_pred_xyz = []
    all_log_r = []
    all_valid_ids = []

    print("🔮 Extracting TTA Features & Logits...")
    t0 = time.time()

    with torch.no_grad():
        for pv, fnames, valid in loader:
            pv = pv.to(device, non_blocking=True)
            pv_flip = torch.flip(pv, dims=[3])  # Horizontal Flip TTA

            # CLIP Embeddings
            out1 = clip_model.get_image_features(pixel_values=pv)
            out2 = clip_model.get_image_features(pixel_values=pv_flip)
            
            f1 = out1.image_embeds if hasattr(out1, 'image_embeds') else (
                 out1.pooler_output if hasattr(out1, 'pooler_output') else out1)
            
            f2 = out2.image_embeds if hasattr(out2, 'image_embeds') else (
                 out2.pooler_output if hasattr(out2, 'pooler_output') else out2)
            
            # Average Embeddings (TTA)
            feats = F.normalize(f1 + f2, dim=-1)

            # Predictions
            c_logits, p_xyz, l_r = adapter(feats)
            cnt_logits = country_model(feats)

            c_probs = F.softmax(c_logits, dim=-1)
            cnt_probs = F.softmax(cnt_logits, dim=-1)

            valid_np = valid.numpy()
            for i in range(len(fnames)):
                if valid_np[i]:
                    all_cell_probs.append(c_probs[i].cpu())
                    all_country_probs.append(cnt_probs[i].cpu())
                    all_pred_xyz.append(p_xyz[i].cpu())
                    all_log_r.append(l_r[i].cpu())
                    all_valid_ids.append(fnames[i])

    all_cell_probs = torch.stack(all_cell_probs)
    all_country_probs = torch.stack(all_country_probs)
    all_pred_xyz = torch.stack(all_pred_xyz)
    all_log_r = torch.stack(all_log_r)

    valid_cells_mask = (cell_to_country_idx_t >= 0).cpu()

    # Candidate configurations to test
    candidates = [
        ('submission_ultimate_A.csv', 0.70, 0.82, 8),   # Optimized TTA + Strong Alpha
        ('submission_ultimate_B.csv', 0.75, 0.85, 6),   # Focused K=6 + High Alpha
        ('submission_ultimate_C.csv', 0.65, 0.80, 10),  # Smooth K=10
    ]

    for out_name, weight, alpha, top_k in candidates:
        cell_country_probs = all_country_probs[:, cell_to_country_idx_t.clamp(min=0).cpu()]
        cell_country_probs = cell_country_probs * valid_cells_mask.float().unsqueeze(0)

        # Apply Sharpened Country Prior
        adjusted = all_cell_probs * (cell_country_probs ** weight + 1e-8)
        adjusted = adjusted / adjusted.sum(dim=-1, keepdim=True)

        top_p, top_i = torch.topk(adjusted, k=top_k, dim=-1)
        top_p = top_p / top_p.sum(dim=-1, keepdim=True)

        centers = cell_xyz_t.cpu()[top_i]
        cell_xyz = F.normalize(torch.sum(centers * top_p.unsqueeze(-1), dim=1), dim=-1)
        final_xyz = F.normalize(alpha * cell_xyz + (1.0 - alpha) * all_pred_xyz, dim=-1)

        lat, lon = xyz_to_latlon(final_xyz)
        radii = torch.expm1(all_log_r.clamp(max=11.0)).numpy()
        radii = np.clip(radii, 50.0, 5000.0)

        with open(out_name, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['image_id', 'pred_lat', 'pred_lon', 'pred_radius_km'])
            for img_id, la, lo, r in zip(all_valid_ids, lat, lon, radii):
                w.writerow([img_id, f"{la:.6f}", f"{lo:.6f}", f"{r:.2f}"])

        print(f"💾 Generated {out_name} | Weight: {weight} | Alpha: {alpha} | Top_K: {top_k}")

    print(f"\n✨ Done in {time.time()-t0:.1f}s!")

if __name__ == '__main__':
    main()