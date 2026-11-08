"""
smart_ensemble_v2.py - Ensemble zero-shot GeoCLIP (K=5) with adapter v2

STRATEGY:
    - Where models AGREE (within 800km): blend 85/15
    - Where models DISAGREE: trust zero-shot only
    - Radius: prefer adapter's (calibrated to actual error)
"""

import csv
import numpy as np
import pandas as pd


ZEROSHOT_CSV = 'submission_geoclip.csv'          # 45.59 (K=5 zero-shot)
ADAPTER_CSV  = 'submission_adapter_v2.csv'       # 33.70 (adapter v2)
OUTPUT_CSV   = 'submission_ensemble_v3.csv'

# When models agree, blend with these weights (favor zero-shot)
W_ZS = 0.85
W_AD = 0.15

# Agreement threshold in km
AGREE_THRESH = 800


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


# Load both
print("Loading submissions...")
zs = pd.read_csv(ZEROSHOT_CSV).set_index('image_id')
ad = pd.read_csv(ADAPTER_CSV).set_index('image_id')
j = zs.join(ad, lsuffix='_zs', rsuffix='_ad', how='inner')
print(f"Matched: {len(j)}/500")

# Disagreement analysis
dist = haversine(
    j['pred_lat_zs'].values, j['pred_lon_zs'].values,
    j['pred_lat_ad'].values, j['pred_lon_ad'].values
)

print(f"\nModel disagreement:")
print(f"  Median: {np.median(dist):.0f} km")
print(f"  Mean:   {np.mean(dist):.0f} km")
for t in [200, 500, 800, 1500, 3000]:
    pct = np.mean(dist < t) * 100
    print(f"  Agree within {t:>5} km: {pct:5.1f}%")

# Convert to XYZ
xyz_zs = latlon_to_xyz(j['pred_lat_zs'].values, j['pred_lon_zs'].values)
xyz_ad = latlon_to_xyz(j['pred_lat_ad'].values, j['pred_lon_ad'].values)

# Smart blend
agree_mask = dist < AGREE_THRESH

# Where they agree: weighted blend
blended = W_ZS * xyz_zs + W_AD * xyz_ad
blended = blended / np.linalg.norm(blended, axis=-1, keepdims=True)

# Where they disagree: use zero-shot only
final_xyz = np.where(agree_mask[:, None], blended, xyz_zs)
final_xyz = final_xyz / np.linalg.norm(final_xyz, axis=-1, keepdims=True)

# Radius: prefer adapter's tighter radius where they agree, zero-shot elsewhere
r_zs = j['pred_radius_km_zs'].values
r_ad = j['pred_radius_km_ad'].values

# When agree, use weighted min (favor tighter but not too aggressive)
r_agree = 0.5 * np.minimum(r_zs, r_ad) + 0.5 * (W_ZS * r_zs + W_AD * r_ad)

# When disagree, use zero-shot radius (bump it up slightly since disagreement = uncertainty)
r_disagree = r_zs * 1.1

r_final = np.where(agree_mask, r_agree, r_disagree)
r_final = np.clip(r_final, 50.0, 5000.0)

# Convert back to lat/lon
ens_lat, ens_lon = xyz_to_latlon(final_xyz)

# Save
with open(OUTPUT_CSV, 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['image_id', 'pred_lat', 'pred_lon', 'pred_radius_km'])
    for img_id, la, lo, r in zip(j.index, ens_lat, ens_lon, r_final):
        w.writerow([img_id, f"{la:.6f}", f"{lo:.6f}", f"{r:.2f}"])

n_agree = int(agree_mask.sum())
print(f"\nEnsemble stats:")
print(f"  Blended (agree):    {n_agree}/500")
print(f"  Zero-shot only:     {500-n_agree}/500")
print(f"  Weights (agree):    {W_ZS} ZS + {W_AD} AD")
print(f"  Threshold:          {AGREE_THRESH} km")
print(f"\nRadius:")
print(f"  Median: {np.median(r_final):.0f} km")
print(f"  Mean:   {np.mean(r_final):.0f} km")
print(f"\nWrote {len(j)} rows to {OUTPUT_CSV}")