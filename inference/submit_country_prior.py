"""
Combine adapter predictions with country classifier prior.
For each test image:
  - Get adapter's cell probabilities
  - Get country classifier's country probabilities
  - Reweight cells by: cell_prob * country_prob(country_of_cell)
"""
import os
import csv
import time
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from geoclip import GeoCLIP
from torch.utils.data import Dataset, DataLoader
import reverse_geocoder as rg


TEST_DIR      = 'test_images_sampled'
ADAPTER_PATH  = 'models/adapter_combined.pth'
COUNTRY_PATH  = 'models/country_classifier.pth'
OUTPUT_CSV    = 'submission_country_prior.csv'
BATCH_SIZE    = 32
TOP_K         = 10
ALPHA         = 0.75

# Prior strength: how much to trust country classifier
# 0.0 = ignore country prior (same as before)
# 1.0 = strong country prior
# Start conservative
COUNTRY_WEIGHT = 0.5


def latlon_to_xyz_np(lat, lon):
    lat_r = np.radians(lat); lon_r = np.radians(lon)
    return np.stack([
        np.cos(lat_r) * np.cos(lon_r),
        np.cos(lat_r) * np.sin(lon_r),
        np.sin(lat_r)
    ], axis=-1)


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


class CountryClassifier(nn.Module):
    def __init__(self, feat_dim=768, n_countries=100, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(feat_dim), nn.Dropout(dropout),
            nn.Linear(feat_dim, 512), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(512, 256), nn.GELU(), nn.Dropout(dropout * 0.5),
            nn.Linear(256, n_countries),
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
    device = torch.device('cuda')
    print(f"Device: {device}")

    # ---- Load adapter ----
    print(f"\nLoading adapter...")
    adapter_ckpt = torch.load(ADAPTER_PATH, map_location=device, weights_only=False)
    n_cells = adapter_ckpt['n_cells']
    cell_latlon = adapter_ckpt['cell_latlon']
    print(f"  Adapter val: {adapter_ckpt['best_median']:.0f} km, {n_cells} cells")

    adapter = AdapterV2(768, n_cells, adapter_ckpt.get('dropout', 0.4))
    adapter.load_state_dict(adapter_ckpt['model_state_dict'])
    adapter.to(device).eval()

    # ---- Load country classifier ----
    print(f"\nLoading country classifier...")
    country_ckpt = torch.load(COUNTRY_PATH, map_location=device, weights_only=False)
    country_list = country_ckpt['country_list']
    country_to_idx = {c: i for i, c in enumerate(country_list)}
    print(f"  Country classifier: {country_ckpt['best_val_acc']:.1f}% val acc, {len(country_list)} classes")

    country_model = CountryClassifier(768, country_ckpt['n_classes'], country_ckpt['dropout'])
    country_model.load_state_dict(country_ckpt['model_state_dict'])
    country_model.to(device).eval()

    # ---- Get country for each cell centroid ----
    print(f"\nMapping cells to countries...")
    cell_coords = [(cell_latlon[i, 0], cell_latlon[i, 1]) for i in range(n_cells)]
    cell_countries = [r['cc'] for r in rg.search(cell_coords, mode=1)]

    # Map each cell to its country's index in the classifier's list
    # If country not in classifier (rare), use 'OTHER' or leave unmapped
    cell_to_country_idx = []
    n_unmapped = 0
    for cc in cell_countries:
        if cc in country_to_idx:
            cell_to_country_idx.append(country_to_idx[cc])
        elif 'OTHER' in country_to_idx:
            cell_to_country_idx.append(country_to_idx['OTHER'])
            n_unmapped += 1
        else:
            cell_to_country_idx.append(-1)
            n_unmapped += 1

    print(f"  Cells mapped: {n_cells - n_unmapped}/{n_cells}")
    cell_to_country_idx_t = torch.tensor(cell_to_country_idx, device=device)

    # Precompute XYZ for cells
    cell_xyz_np = latlon_to_xyz_np(cell_latlon[:, 0], cell_latlon[:, 1]).astype(np.float32)
    cell_xyz_t = torch.from_numpy(cell_xyz_np).to(device)

    # ---- CLIP encoder ----
    print("\nLoading CLIP encoder...")
    full = GeoCLIP()
    processor = full.image_encoder.image_processor
    clip_model = full.image_encoder.CLIP.to(device).eval()
    del full
    torch.cuda.empty_cache()

    # ---- Predict ----
    filenames = sorted([f for f in os.listdir(TEST_DIR) if f.lower().endswith('.jpg')])
    dataset = TestDataset(filenames, TEST_DIR, processor)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)

    all_ids, all_lats, all_lons, all_radii = [], [], [], []
    t0 = time.time()

    with torch.no_grad():
        for batch_idx, (pv, fnames, valid) in enumerate(loader):
            pv = pv.to(device, non_blocking=True)
            clip_out = clip_model.get_image_features(pixel_values=pv)
            feats = clip_out.image_embeds if hasattr(clip_out, 'image_embeds') else (
                clip_out.pooler_output if hasattr(clip_out, 'pooler_output') else clip_out)

            # Adapter predictions
            cell_logits, pred_xyz, log_r = adapter(feats)
            cell_probs = F.softmax(cell_logits, dim=-1)   # (B, n_cells)

            # Country predictions
            country_logits = country_model(feats)
            country_probs = F.softmax(country_logits, dim=-1)  # (B, n_countries)

            # For each cell, look up its country's probability
            # cell_to_country_idx_t: (n_cells,) -> index into country_probs
            # We want: cell_country_probs[b, c] = country_probs[b, cell_to_country_idx_t[c]]
            valid_cells_mask = (cell_to_country_idx_t >= 0)   # (n_cells,)
            cell_country_probs = country_probs[:, cell_to_country_idx_t.clamp(min=0)]  # (B, n_cells)

            # Zero out unmapped cells (rare)
            cell_country_probs = cell_country_probs * valid_cells_mask.float().unsqueeze(0)

            # COMBINE: cell prob × (country prob ^ weight)
            # Higher weight = stronger prior toward country classifier
            adjusted_probs = cell_probs * (cell_country_probs ** COUNTRY_WEIGHT + 1e-8)

            # Renormalize
            adjusted_probs = adjusted_probs / adjusted_probs.sum(dim=-1, keepdim=True)

            # Standard decoding on ADJUSTED probs
            top_p, top_i = torch.topk(adjusted_probs, k=TOP_K, dim=-1)
            top_p = top_p / top_p.sum(dim=-1, keepdim=True)
            centers = cell_xyz_t[top_i]
            cell_xyz = F.normalize(torch.sum(centers * top_p.unsqueeze(-1), dim=1), dim=-1)
            final_xyz = F.normalize(ALPHA * cell_xyz + (1 - ALPHA) * pred_xyz, dim=-1)

            lat = torch.rad2deg(torch.asin(torch.clamp(final_xyz[:, 2], -1, 1))).cpu().numpy()
            lon = torch.rad2deg(torch.atan2(final_xyz[:, 1], final_xyz[:, 0])).cpu().numpy()
            radii = torch.expm1(log_r.clamp(max=11.0)).cpu().numpy()
            radii = np.clip(radii, 50.0, 5000.0)

            valid_np = valid.numpy()
            for i in range(len(fnames)):
                if valid_np[i]:
                    all_ids.append(fnames[i])
                    all_lats.append(float(lat[i]))
                    all_lons.append(float(lon[i]))
                    all_radii.append(float(radii[i]))

            if (batch_idx + 1) % 5 == 0:
                print(f"  {len(all_ids)}/{len(filenames)} | {time.time()-t0:.0f}s")

    with open(OUTPUT_CSV, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['image_id', 'pred_lat', 'pred_lon', 'pred_radius_km'])
        for i, la, lo, r in zip(all_ids, all_lats, all_lons, all_radii):
            w.writerow([i, f"{la:.6f}", f"{lo:.6f}", f"{r:.2f}"])

    radii_arr = np.array(all_radii)
    print(f"\nWrote {len(all_ids)} to {OUTPUT_CSV}")
    print(f"Radius: med={np.median(radii_arr):.0f}, mean={radii_arr.mean():.0f}")
    print(f"Country weight used: {COUNTRY_WEIGHT}")


if __name__ == '__main__':
    main()