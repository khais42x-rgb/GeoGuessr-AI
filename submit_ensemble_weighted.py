"""
Weighted ensemble: main model dominant, seeds add small diversity.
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


TEST_DIR = 'test_images_sampled'
OUTPUT_CSV = 'submission_ensemble_weighted.csv'
BATCH_SIZE = 32
TOP_K = 10
ALPHA = 0.75

# Weight the main model MUCH higher
CHECKPOINTS_WEIGHTS = [
    ('models/adapter_combined.pth', 0.70),      # main (Kaggle 48.28)
    ('models/adapter_seed_123.pth', 0.10),
    ('models/adapter_seed_456.pth', 0.10),
    ('models/adapter_seed_789.pth', 0.10),
]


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

    adapters = []
    weights = []
    cell_latlon = None
    for ckpt_path, w in CHECKPOINTS_WEIGHTS:
        if not os.path.exists(ckpt_path):
            continue
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        cell_latlon = ckpt['cell_latlon']
        adapter = AdapterV2(768, ckpt['n_cells'], ckpt.get('dropout', 0.4))
        adapter.load_state_dict(ckpt['model_state_dict'])
        adapter.to(device).eval()
        adapters.append(adapter)
        weights.append(w)
        print(f"Loaded {ckpt_path}: weight {w}")

    weights_t = torch.tensor(weights, device=device)

    cell_xyz_np = latlon_to_xyz_np(cell_latlon[:, 0], cell_latlon[:, 1]).astype(np.float32)
    cell_xyz_t = torch.from_numpy(cell_xyz_np).to(device)

    full = GeoCLIP()
    processor = full.image_encoder.image_processor
    clip_model = full.image_encoder.CLIP.to(device).eval()
    del full
    torch.cuda.empty_cache()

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

            all_probs, all_xyz, all_r = [], [], []
            for adapter in adapters:
                cl, px, lr = adapter(feats)
                all_probs.append(F.softmax(cl, dim=-1))
                all_xyz.append(px)
                all_r.append(lr)

            # WEIGHTED average
            probs = torch.zeros_like(all_probs[0])
            pred_xyz = torch.zeros_like(all_xyz[0])
            log_r = torch.zeros_like(all_r[0])
            for i, w in enumerate(weights):
                probs += w * all_probs[i]
                pred_xyz += w * all_xyz[i]
                log_r += w * all_r[i]

            pred_xyz = F.normalize(pred_xyz, dim=-1)

            top_p, top_i = torch.topk(probs, k=TOP_K, dim=-1)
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
    print(f"Radius: med={np.median(radii_arr):.0f}")


if __name__ == '__main__':
    main()