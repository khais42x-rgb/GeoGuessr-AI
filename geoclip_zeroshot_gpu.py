"""
geoclip_zeroshot_gpu.py - GPU-accelerated zero-shot GeoCLIP
Same approach as before but on GPU (30 seconds vs 40 minutes).
Try different TOP_K values easily.
"""

import os
import csv
import time
import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
from PIL import Image
from geoclip import GeoCLIP
from torch.utils.data import Dataset, DataLoader


# ============ CONFIG ============
TEST_DIR   = 'test_images_sampled'
TRAIN_CSV  = 'noised_dataset/ground_truth_coordinates.csv'
OUTPUT_CSV = 'submission_zeroshot_gpu_k10.csv'
TOP_K      = 10    # CHANGE THIS! Try 3, 5, 10, 15
BATCH_SIZE = 32
# =================================


class TestDataset(Dataset):
    def __init__(self, filenames, img_dir, processor):
        self.filenames = filenames
        self.img_dir = img_dir
        self.processor = processor

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        fname = self.filenames[idx]
        path = os.path.join(self.img_dir, fname)
        try:
            image = Image.open(path).convert('RGB')
            pv = self.processor(images=image, return_tensors="pt")["pixel_values"]
            pv = pv.squeeze(0)
            valid = True
        except Exception:
            pv = torch.zeros(3, 224, 224)
            valid = False
        return pv, fname, valid


def latlon_to_xyz(lat, lon):
    lat_r = np.radians(lat); lon_r = np.radians(lon)
    return np.stack([
        np.cos(lat_r) * np.cos(lon_r),
        np.cos(lat_r) * np.sin(lon_r),
        np.sin(lat_r)
    ], axis=-1)


def haversine(lat1, lon1, lat2, lon2):
    R = 6371.0
    lat1r = np.radians(lat1); lat2r = np.radians(lat2)
    dlat = np.radians(lat2 - lat1); dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat/2)**2 + np.cos(lat1r)*np.cos(lat2r)*np.sin(dlon/2)**2
    return 2 * R * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device} | TOP_K: {TOP_K}")

    # ---- Load GeoCLIP with all components on GPU ----
    print("\nLoading GeoCLIP...")
    model = GeoCLIP()
    model.eval()

    image_encoder = model.image_encoder
    image_processor = image_encoder.image_processor
    clip_model = image_encoder.CLIP
    clip_mlp = image_encoder.mlp    # trained MLP after CLIP
    location_encoder = model.location_encoder
    logit_scale = model.logit_scale

    # Move all to GPU
    clip_model.to(device).eval()
    clip_mlp.to(device).eval()
    location_encoder.to(device).eval()
    logit_scale = logit_scale.to(device)

    print("All components on GPU!")

    # ---- Build task-specific GPS gallery from training data ----
    print("\nBuilding GPS gallery from training coords...")
    train_df = pd.read_csv(TRAIN_CSV)
    train_coords = torch.tensor(
        train_df[['latitude', 'longitude']].values,
        dtype=torch.float32
    ).to(device)
    print(f"  Gallery size: {len(train_coords)}")

    # Precompute location features for the entire gallery
    with torch.no_grad():
        location_features = location_encoder(train_coords)
        location_features = F.normalize(location_features, dim=-1)
    print(f"  Gallery features shape: {location_features.shape}")

    # ---- Setup test loader ----
    filenames = sorted([f for f in os.listdir(TEST_DIR)
                        if f.lower().endswith('.jpg')])
    print(f"\nTest images: {len(filenames)}")

    dataset = TestDataset(filenames, TEST_DIR, image_processor)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False,
                        num_workers=0, pin_memory=True)

    # ---- Predict ----
    print("\nRunning zero-shot predictions...")
    all_ids, all_lats, all_lons, all_radii = [], [], [], []
    t0 = time.time()

    train_coords_np = train_coords.cpu().numpy()

    with torch.no_grad():
        for batch_idx, (pixel_values, fnames, valid) in enumerate(loader):
            pixel_values = pixel_values.to(device, non_blocking=True)

            # 1. Extract CLIP features
            clip_out = clip_model.get_image_features(pixel_values=pixel_values)
            if hasattr(clip_out, 'image_embeds'):
                feats = clip_out.image_embeds
            elif hasattr(clip_out, 'pooler_output'):
                feats = clip_out.pooler_output
            else:
                feats = clip_out

            # 2. Pass through GeoCLIP's trained MLP
            image_features = clip_mlp(feats)
            image_features = F.normalize(image_features, dim=-1)

            # 3. Compute similarity with gallery
            similarity = logit_scale.exp() * image_features @ location_features.T

            # 4. Get top-K
            top_p, top_i = torch.topk(similarity, k=TOP_K, dim=-1)
            top_p = F.softmax(top_p, dim=-1)  # normalize to probabilities

            top_p_np = top_p.cpu().numpy()
            top_i_np = top_i.cpu().numpy()

            # 5. Weighted average on sphere
            for i in range(len(fnames)):
                if not valid[i]:
                    continue

                indices = top_i_np[i]
                weights = top_p_np[i]

                # Get top-K coordinates
                top_coords = train_coords_np[indices]  # (K, 2)

                # Convert to XYZ, weighted average, back to lat/lon
                xyz = latlon_to_xyz(top_coords[:, 0], top_coords[:, 1])  # (K, 3)
                xyz_avg = (weights[:, None] * xyz).sum(axis=0)
                xyz_avg = xyz_avg / np.linalg.norm(xyz_avg)

                pred_lat = float(np.degrees(np.arcsin(np.clip(xyz_avg[2], -1, 1))))
                pred_lon = float(np.degrees(np.arctan2(xyz_avg[1], xyz_avg[0])))

                # Radius: spread of top-K around top-1
                top1_lat, top1_lon = top_coords[0]
                if TOP_K > 1:
                    spread = np.mean([
                        haversine(top1_lat, top1_lon, top_coords[k, 0], top_coords[k, 1])
                        for k in range(1, TOP_K)
                    ])
                    radius = float(max(50.0, min(5000.0, spread * 2)))
                else:
                    radius = 200.0

                all_ids.append(fnames[i])
                all_lats.append(pred_lat)
                all_lons.append(pred_lon)
                all_radii.append(radius)

            if (batch_idx + 1) % 5 == 0:
                elapsed = time.time() - t0
                print(f"  {len(all_ids)}/{len(filenames)} | elapsed {elapsed:.0f}s")

    print(f"\nDone in {time.time()-t0:.0f}s")

    # ---- Write CSV ----
    with open(OUTPUT_CSV, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['image_id', 'pred_lat', 'pred_lon', 'pred_radius_km'])
        for i, la, lo, r in zip(all_ids, all_lats, all_lons, all_radii):
            w.writerow([i, f"{la:.6f}", f"{lo:.6f}", f"{r:.2f}"])

    radii_arr = np.array(all_radii)
    print(f"\nWrote {len(all_ids)} predictions to {OUTPUT_CSV}")
    print(f"Radius stats:")
    print(f"  Median: {np.median(radii_arr):.0f} km")
    print(f"  Mean:   {radii_arr.mean():.0f} km")


if __name__ == '__main__':
    main()