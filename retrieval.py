"""
retrieval.py - Nearest neighbor retrieval using CLIP features.
Uses the 139k combined feature bank (19k internal + 120k external).
"""
import os
import csv
import time
import numpy as np
import torch
import torch.nn.functional as F
import pandas as pd
from PIL import Image
from geoclip import GeoCLIP
from torch.utils.data import Dataset, DataLoader


TEST_DIR      = 'test_images_sampled'
INT_FEATURES  = 'models/geoclip_train_features.npz'
EXT_FEATURES  = 'models/openclip_external_features.npz'
OUTPUT_CSV    = 'submission_retrieval.csv'
BATCH_SIZE    = 32
TOP_K         = 5   # nearest neighbors to average


def latlon_to_xyz(lat, lon):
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


def haversine(lat1, lon1, lat2, lon2):
    R = 6371.0
    lat1r = np.radians(lat1); lat2r = np.radians(lat2)
    dlat = np.radians(lat2 - lat1); dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat/2)**2 + np.cos(lat1r)*np.cos(lat2r)*np.sin(dlon/2)**2
    return 2 * R * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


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

    # Load features + coords
    print("\nLoading feature banks...")
    int_data = np.load(INT_FEATURES, allow_pickle=True)
    ext_data = np.load(EXT_FEATURES, allow_pickle=True)

    all_features = np.concatenate([int_data['features'], ext_data['features']]).astype(np.float32)
    all_lats = np.concatenate([int_data['lats'], ext_data['lats']]).astype(np.float32)
    all_lons = np.concatenate([int_data['lons'], ext_data['lons']]).astype(np.float32)

    print(f"  Total reference: {len(all_features)}")

    # Normalize features for cosine similarity
    features_norm = all_features / np.linalg.norm(all_features, axis=1, keepdims=True)
    features_gpu = torch.from_numpy(features_norm).to(device)

    # Precompute XYZ for reference
    ref_xyz = latlon_to_xyz(all_lats, all_lons).astype(np.float32)

    # Load CLIP encoder
    print("\nLoading CLIP encoder...")
    full = GeoCLIP()
    processor = full.image_encoder.image_processor
    clip_model = full.image_encoder.CLIP.to(device).eval()
    del full
    torch.cuda.empty_cache()

    # Extract test features
    filenames = sorted([f for f in os.listdir(TEST_DIR) if f.lower().endswith('.jpg')])
    print(f"\nTest: {len(filenames)}")

    dataset = TestDataset(filenames, TEST_DIR, processor)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)

    all_ids, all_pred_lat, all_pred_lon, all_radii = [], [], [], []
    t0 = time.time()

    with torch.no_grad():
        for batch_idx, (pv, fnames, valid) in enumerate(loader):
            pv = pv.to(device, non_blocking=True)
            clip_out = clip_model.get_image_features(pixel_values=pv)
            feats = clip_out.image_embeds if hasattr(clip_out, 'image_embeds') else (
                clip_out.pooler_output if hasattr(clip_out, 'pooler_output') else clip_out)

            # Normalize
            feats = F.normalize(feats, dim=-1)

            # Cosine similarity against ALL 139k references
            sims = feats @ features_gpu.T   # (batch, 139k)

            # Top-K
            top_sims, top_idx = torch.topk(sims, k=TOP_K, dim=-1)

            top_sims_np = top_sims.cpu().numpy()
            top_idx_np = top_idx.cpu().numpy()

            for i in range(len(fnames)):
                if not valid[i]:
                    continue

                # Get top-K coordinates
                indices = top_idx_np[i]
                sims_i = top_sims_np[i]

                # Convert similarities to weights via softmax
                exp_sims = np.exp(sims_i * 20)  # sharpen with temperature 20
                weights = exp_sims / exp_sims.sum()

                # XYZ weighted average on sphere
                xyz_avg = np.sum(ref_xyz[indices] * weights[:, None], axis=0)
                xyz_avg = xyz_avg / np.linalg.norm(xyz_avg)

                lat_pred = float(np.degrees(np.arcsin(np.clip(xyz_avg[2], -1, 1))))
                lon_pred = float(np.degrees(np.arctan2(xyz_avg[1], xyz_avg[0])))

                # Radius: average distance between top-1 and top-K
                top1_lat, top1_lon = all_lats[indices[0]], all_lons[indices[0]]
                spread = np.mean([
                    haversine(top1_lat, top1_lon, all_lats[indices[k]], all_lons[indices[k]])
                    for k in range(1, TOP_K)
                ])
                radius = float(max(100.0, min(3000.0, spread * 1.5)))

                all_ids.append(fnames[i])
                all_pred_lat.append(lat_pred)
                all_pred_lon.append(lon_pred)
                all_radii.append(radius)

            if (batch_idx + 1) % 5 == 0:
                print(f"  {len(all_ids)}/{len(filenames)} | {time.time()-t0:.0f}s")

    with open(OUTPUT_CSV, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['image_id', 'pred_lat', 'pred_lon', 'pred_radius_km'])
        for i, la, lo, r in zip(all_ids, all_pred_lat, all_pred_lon, all_radii):
            w.writerow([i, f"{la:.6f}", f"{lo:.6f}", f"{r:.2f}"])

    radii_arr = np.array(all_radii)
    print(f"\nWrote {len(all_ids)} to {OUTPUT_CSV}")
    print(f"Radius: med={np.median(radii_arr):.0f}, mean={radii_arr.mean():.0f}")


if __name__ == '__main__':
    main()