"""
geoclip_submission.py - Generate Kaggle submission using GeoCLIP zero-shot
Uses training set coordinates as the GPS gallery (task-specific).
"""
import os
import csv
import time
import torch
import pandas as pd
import numpy as np
from PIL import Image
from geoclip import GeoCLIP

# ============ CONFIG ============
TEST_DIR   = 'test_images_sampled'
OUTPUT_CSV = 'submission_geoclip.csv'
TRAIN_CSV  = 'noised_dataset/ground_truth_coordinates.csv'
TOP_K      = 5   # average top-K predictions for smoother output
# =================================

print("Loading GeoCLIP...")
model = GeoCLIP()   # CPU (library bugs on GPU)
model.eval()

# Build task-specific GPS gallery from training coordinates
print("Building task-specific GPS gallery...")
train_df = pd.read_csv(TRAIN_CSV)
train_coords = torch.tensor(
    train_df[['latitude', 'longitude']].values,
    dtype=torch.float32
)
print(f"  Gallery size: {len(train_coords)}")

# Replace GeoCLIP's default gallery with our task-specific one
model.gps_gallery = train_coords

# Find test images
files = sorted([f for f in os.listdir(TEST_DIR) if f.lower().endswith('.jpg')])
print(f"\nFound {len(files)} test images")

# Predict
results = []
t0 = time.time()

with torch.no_grad():
    for i, fname in enumerate(files):
        img_path = os.path.join(TEST_DIR, fname)

        # Predict top-K coordinates
        top_gps, top_prob = model.predict(img_path, top_k=TOP_K)
        top_gps  = top_gps.cpu().numpy()      # (K, 2)
        top_prob = top_prob.cpu().numpy()     # (K,)
        top_prob = top_prob / top_prob.sum()

        # Weighted average of top-K on the sphere (safer than averaging lat/lon)
        lats = np.radians(top_gps[:, 0])
        lons = np.radians(top_gps[:, 1])
        x = np.cos(lats) * np.cos(lons)
        y = np.cos(lats) * np.sin(lons)
        z = np.sin(lats)

        mean_x = (x * top_prob).sum()
        mean_y = (y * top_prob).sum()
        mean_z = (z * top_prob).sum()

        norm = np.sqrt(mean_x**2 + mean_y**2 + mean_z**2)
        mean_x /= norm; mean_y /= norm; mean_z /= norm

        pred_lat = float(np.degrees(np.arcsin(np.clip(mean_z, -1, 1))))
        pred_lon = float(np.degrees(np.arctan2(mean_y, mean_x)))

        # Radius: use spread of top-K as uncertainty proxy
        # Average distance between top-1 and others
        top1_lat, top1_lon = top_gps[0]
        R = 6371.0
        def hav(la1, lo1, la2, lo2):
            la1, la2 = np.radians(la1), np.radians(la2)
            dla = la2 - la1
            dlo = np.radians(lo2 - lo1)
            a = np.sin(dla/2)**2 + np.cos(la1)*np.cos(la2)*np.sin(dlo/2)**2
            return 2*R*np.arcsin(np.sqrt(np.clip(a, 0, 1)))
        spread = np.mean([hav(top1_lat, top1_lon, top_gps[k,0], top_gps[k,1])
                          for k in range(1, TOP_K)])
        radius_km = float(max(50.0, min(5000.0, spread * 2)))

        results.append({
            'image_id': fname,
            'pred_lat': pred_lat,
            'pred_lon': pred_lon,
            'pred_radius_km': radius_km,
        })

        if (i + 1) % 25 == 0:
            elapsed = time.time() - t0
            eta = elapsed / (i+1) * (len(files) - i - 1)
            print(f"  {i+1}/{len(files)} | elapsed {elapsed:.0f}s | eta {eta:.0f}s")

# Write CSV
with open(OUTPUT_CSV, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=['image_id', 'pred_lat', 'pred_lon', 'pred_radius_km'])
    w.writeheader()
    for r in results:
        w.writerow({
            'image_id': r['image_id'],
            'pred_lat': f"{r['pred_lat']:.6f}",
            'pred_lon': f"{r['pred_lon']:.6f}",
            'pred_radius_km': f"{r['pred_radius_km']:.2f}",
        })

print(f"\n{'='*50}")
print(f"Done in {time.time()-t0:.0f}s")
print(f"Wrote {len(results)} rows to {OUTPUT_CSV}")
print(f"\nRadius stats:")
radii = [r['pred_radius_km'] for r in results]
print(f"  Min:    {min(radii):.0f} km")
print(f"  Median: {np.median(radii):.0f} km")
print(f"  Max:    {max(radii):.0f} km")