"""
geoclip_finetuned_submission.py - Rules-compliant Kaggle submission

PIPELINE:
    1. Extract GeoCLIP features from 500 test images (~2 min on GPU)
    2. Pass through trained adapter to get cell probs + xyz
    3. Decode via top-K cell averaging + xyz refinement
    4. Write submission CSV
"""

import os
import csv
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from geoclip import GeoCLIP
from torch.utils.data import Dataset, DataLoader


# ============ CONFIG ============
TEST_DIR      = 'test_images_sampled'
ADAPTER_PATH  = 'models/geoclip_adapter.pth'
OUTPUT_CSV    = 'submission_geoclip_finetuned.csv'
BATCH_SIZE    = 32

TOP_K         = 10
ALPHA         = 0.75    # blend: cell prediction vs xyz regression
RADIUS_SCALE  = 1.0     # will calibrate below
# =================================


EARTH_RADIUS_KM = 6371.0

def latlon_to_xyz_np(lat, lon):
    lat_r = np.radians(np.asarray(lat, dtype=np.float64))
    lon_r = np.radians(np.asarray(lon, dtype=np.float64))
    x = np.cos(lat_r) * np.cos(lon_r)
    y = np.cos(lat_r) * np.sin(lon_r)
    z = np.sin(lat_r)
    return np.stack([x, y, z], axis=-1)


# Same adapter as training
class GeoCLIPAdapter(nn.Module):
    def __init__(self, feat_dim=768, n_cells=75, dropout=0.3):
        super().__init__()
        self.n_cells = n_cells
        self.trunk = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Dropout(dropout),
            nn.Linear(feat_dim, 512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
        )
        self.cell_head = nn.Linear(256, n_cells)
        self.xyz_head  = nn.Sequential(
            nn.Linear(256, 64), nn.GELU(), nn.Linear(64, 3)
        )
        self.conf_head = nn.Sequential(
            nn.Linear(256, 32), nn.GELU(), nn.Linear(32, 1)
        )

    def forward(self, feats):
        h = self.trunk(feats)
        cell_logits = self.cell_head(h)
        xyz = F.normalize(self.xyz_head(h), dim=-1, eps=1e-8)
        log_r = self.conf_head(h).squeeze(-1)
        return cell_logits, xyz, log_r


class TestDataset(Dataset):
    def __init__(self, filenames, img_dir, processor):
        self.filenames = filenames
        self.img_dir = img_dir
        self.processor = processor

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        fname = self.filenames[idx]
        img_path = os.path.join(self.img_dir, fname)
        try:
            image = Image.open(img_path).convert('RGB')
            pv = self.processor(images=image, return_tensors="pt")["pixel_values"]
            pv = pv.squeeze(0)
            valid = True
        except Exception:
            pv = torch.zeros(3, 224, 224)
            valid = False
        return pv, fname, valid


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # ---- Load adapter ----
    print(f"\nLoading adapter from {ADAPTER_PATH}...")
    ckpt = torch.load(ADAPTER_PATH, map_location=device, weights_only=False)
    n_cells = ckpt['n_cells']
    cell_latlon = ckpt['cell_latlon']
    dropout = ckpt.get('dropout', 0.3)

    adapter = GeoCLIPAdapter(feat_dim=768, n_cells=n_cells, dropout=dropout)
    adapter.load_state_dict(ckpt['model_state_dict'])
    adapter.to(device).eval()

    print(f"  Adapter val median (during training): {ckpt['best_median']:.1f} km")
    print(f"  n_cells: {n_cells}")

    # Cell centers as XYZ
    cell_xyz_np = latlon_to_xyz_np(cell_latlon[:, 0], cell_latlon[:, 1]).astype(np.float32)
    cell_xyz_t  = torch.from_numpy(cell_xyz_np).to(device)

    # ---- Load GeoCLIP image encoder ----
    print("\nLoading GeoCLIP image encoder...")
    full_model = GeoCLIP()
    image_encoder = full_model.image_encoder
    image_processor = image_encoder.image_processor
    clip_model = image_encoder.CLIP
    clip_model.to(device).eval()

    del full_model, image_encoder
    torch.cuda.empty_cache()
    print("Ready!")

    # ---- Setup test loader ----
    filenames = sorted([f for f in os.listdir(TEST_DIR)
                        if f.lower().endswith('.jpg')])
    print(f"\nTest images: {len(filenames)}")

    dataset = TestDataset(filenames, TEST_DIR, image_processor)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False,
                        num_workers=0, pin_memory=True)

    # ---- Predict ----
    print("\nRunning predictions...")
    all_ids, all_lats, all_lons, all_radii = [], [], [], []
    t0 = time.time()

    with torch.no_grad():
        for batch_idx, (pixel_values, fnames, valid) in enumerate(loader):
            pixel_values = pixel_values.to(device, non_blocking=True)

            # Extract CLIP features
            clip_out = clip_model.get_image_features(pixel_values=pixel_values)
            if hasattr(clip_out, 'image_embeds'):
                feats = clip_out.image_embeds
            elif hasattr(clip_out, 'pooler_output'):
                feats = clip_out.pooler_output
            else:
                feats = clip_out

            # Run adapter
            cell_logits, pred_xyz, log_r = adapter(feats)

            # Decode: top-K cells + xyz blend
            probs = F.softmax(cell_logits, dim=-1)
            top_p, top_i = torch.topk(probs, k=TOP_K, dim=-1)
            top_p = top_p / top_p.sum(dim=-1, keepdim=True)
            centers = cell_xyz_t[top_i]                # (B, K, 3)
            cell_xyz = torch.sum(centers * top_p.unsqueeze(-1), dim=1)
            cell_xyz = F.normalize(cell_xyz, dim=-1)
            final_xyz = F.normalize(ALPHA * cell_xyz + (1 - ALPHA) * pred_xyz, dim=-1)

            # Convert to lat/lon
            lat_rad = torch.asin(torch.clamp(final_xyz[:, 2], -1, 1))
            lon_rad = torch.atan2(final_xyz[:, 1], final_xyz[:, 0])
            lats = torch.rad2deg(lat_rad).cpu().numpy()
            lons = torch.rad2deg(lon_rad).cpu().numpy()

            # Convert log_r → km, calibrate, clamp
            radii = torch.expm1(log_r.clamp(max=11.0)).cpu().numpy()
            radii = np.clip(radii * RADIUS_SCALE, 50.0, 5000.0)

            valid_np = valid.numpy()
            for i in range(len(fnames)):
                if valid_np[i]:
                    all_ids.append(fnames[i])
                    all_lats.append(float(lats[i]))
                    all_lons.append(float(lons[i]))
                    all_radii.append(float(radii[i]))

            if (batch_idx + 1) % 5 == 0:
                elapsed = time.time() - t0
                print(f"  {len(all_ids)}/{len(filenames)} | "
                      f"elapsed {elapsed:.0f}s")

    print(f"\nInference done in {time.time()-t0:.0f}s")

    # ---- Write CSV ----
    with open(OUTPUT_CSV, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['image_id', 'pred_lat', 'pred_lon', 'pred_radius_km'])
        for i, la, lo, r in zip(all_ids, all_lats, all_lons, all_radii):
            w.writerow([i, f"{la:.6f}", f"{lo:.6f}", f"{r:.2f}"])

    print(f"\nWrote {len(all_ids)} predictions to {OUTPUT_CSV}")

    # Radius stats
    radii_arr = np.array(all_radii)
    print(f"\nRadius stats:")
    print(f"  Min:    {radii_arr.min():.0f} km")
    print(f"  Median: {np.median(radii_arr):.0f} km")
    print(f"  Mean:   {radii_arr.mean():.0f} km")
    print(f"  Max:    {radii_arr.max():.0f} km")


if __name__ == '__main__':
    main()