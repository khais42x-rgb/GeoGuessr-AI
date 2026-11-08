"""
smart_ensemble.py - Only ensemble where models agree; use zero-shot elsewhere.
Also try multiple weight strategies and see radius stats without uploading.
"""

import csv
import numpy as np
import pandas as pd


def latlon_to_xyz(lat, lon):
    lat_r = np.radians(lat); lon_r = np.radians(lon)
    return np.stack([
        np.cos(lat_r) * np.cos(lon_r),
        np.cos(lat_r) * np.sin(lon_r),
        np.sin(lat_r)
    ], axis=-1)


def xyz_to_latlon(xyz):
    norm = np.linalg.norm(xyz, axis=-1, keepdims=True)
    xyz = xyz / np.clip(norm, 1e-8, None)
    x, y, z = xyz[..., 0], xyz[..., 1], xyz[..., 2]
    lat = np.degrees(np.arcsin(np.clip(z, -1, 1)))
    lon = np.degrees(np.arctan2(y, x))
    return lat, lon


def haversine(lat1, lon1, lat2, lon2):
    R = 6371.0
    lat1r = np.radians(lat1); lat2r = np.radians(lat2)
    dlat = np.radians(lat2 - lat1); dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat/2)**2 + np.cos(lat1r)*np.cos(lat2r)*np.sin(dlon/2)**2
    return 2 * R * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


df1 = pd.read_csv('submission_geoclip.csv').set_index('image_id')            # zero-shot
df2 = pd.read_csv('submission_geoclip_finetuned.csv').set_index('image_id')  # adapter
j = df1.join(df2, lsuffix='_zs', rsuffix='_ad', how='inner')
print(f"Matched: {len(j)}")

# Disagreement between the two models
dist = haversine(
    j['pred_lat_zs'].values, j['pred_lon_zs'].values,
    j['pred_lat_ad'].values, j['pred_lon_ad'].values
)

# ---- Analysis ----
print("\n=== DISAGREEMENT ANALYSIS ===")
print(f"Median: {np.median(dist):.0f} km")
print(f"Mean:   {np.mean(dist):.0f} km")
print(f"Max:    {np.max(dist):.0f} km")

# Breakdown
buckets = [100, 500, 1000, 2000, 5000, 15000]
for b in buckets:
    pct = np.mean(dist < b) * 100
    print(f"  Agree within {b:>5} km: {pct:5.1f}%")

# ---- Strategy: use zero-shot for high-disagreement, ensemble for agreement ----
print("\n=== SMART ENSEMBLE STRATEGIES ===\n")

for THRESH in [200, 500, 1000, 2000]:
    print(f"--- Strategy: agree threshold = {THRESH} km ---")

    xyz_zs = latlon_to_xyz(j['pred_lat_zs'].values, j['pred_lon_zs'].values)
    xyz_ad = latlon_to_xyz(j['pred_lat_ad'].values, j['pred_lon_ad'].values)

    # When models agree, average them; when they disagree, trust zero-shot
    agree_mask = dist < THRESH

    # Ensemble: average XYZ (only where they agree)
    xyz_ensemble = np.where(
        agree_mask[:, None],
        0.6 * xyz_zs + 0.4 * xyz_ad,  # blend
        xyz_zs                          # trust zero-shot
    )
    xyz_ensemble = xyz_ensemble / np.linalg.norm(xyz_ensemble, axis=-1, keepdims=True)

    # Radii: when agree, use tighter (adapter is tighter); when disagree, use zero-shot's
    r_zs = j['pred_radius_km_zs'].values
    r_ad = j['pred_radius_km_ad'].values

    r_ensemble = np.where(
        agree_mask,
        np.minimum(r_zs, r_ad),   # tight when agreeing (confidence)
        r_zs                        # zero-shot's radius when disagreeing
    )

    n_agree = int(agree_mask.sum())
    n_disagree = len(j) - n_agree

    print(f"  Agreed: {n_agree}/500 → ensemble  |  Disagreed: {n_disagree}/500 → zero-shot only")
    print(f"  Median radius: {np.median(r_ensemble):.0f} km")

    # Save
    output_file = f'submission_smart_ensemble_t{THRESH}.csv'
    lat, lon = xyz_to_latlon(xyz_ensemble)

    with open(output_file, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['image_id', 'pred_lat', 'pred_lon', 'pred_radius_km'])
        for img_id, la, lo, r in zip(j.index, lat, lon, r_ensemble):
            w.writerow([img_id, f"{la:.6f}", f"{lo:.6f}", f"{r:.2f}"])

    print(f"  Saved: {output_file}\n")

print("\n=== RECOMMENDATION ===")
print("Upload strategies in order of expected safety:")
print("  1. t500  → conservative (mostly zero-shot)")
print("  2. t1000 → medium (more ensemble)")
print("  3. t2000 → aggressive (mostly ensemble)")
print()
print("Try t500 first. If it scores well, try t1000.")
print("Keep zero-shot submission_geoclip.csv as safety backup.")