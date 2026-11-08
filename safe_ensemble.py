"""
safe_ensemble.py - Ensemble ONLY rules-compliant models
Combines: adapter v2 (33.70) + DINOv2 (5.71) + v2 ResNet (2.70)
All use foundation models + custom trained heads only.
"""
import csv
import numpy as np
import pandas as pd

SUBMISSIONS = [
    ('submission_adapter_v2.csv', 0.75),  # highest weight - best safe score
    ('submission_dinov2.csv',     0.15),  # some diversity
    ('submission.csv',            0.10),  # small ResNet weight
]
OUTPUT = 'submission_safe_ensemble.csv'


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


# Load all
dfs = []
for fname, weight in SUBMISSIONS:
    df = pd.read_csv(fname).set_index('image_id')
    dfs.append((df, weight))
    print(f"Loaded {fname}: {len(df)} rows, weight {weight}")

# Get common indices
common = dfs[0][0].index
for df, _ in dfs[1:]:
    common = common.intersection(df.index)

print(f"\nCommon images: {len(common)}")

# Weighted sphere average
sum_xyz = np.zeros((len(common), 3))
sum_radius = np.zeros(len(common))
sum_weight = 0

for df, weight in dfs:
    df_c = df.loc[common]
    xyz = latlon_to_xyz(df_c['pred_lat'].values, df_c['pred_lon'].values)
    sum_xyz += weight * xyz
    sum_radius += weight * df_c['pred_radius_km'].values
    sum_weight += weight

sum_xyz = sum_xyz / np.linalg.norm(sum_xyz, axis=-1, keepdims=True)
final_lat, final_lon = xyz_to_latlon(sum_xyz)
final_radius = sum_radius / sum_weight

# Write
with open(OUTPUT, 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['image_id', 'pred_lat', 'pred_lon', 'pred_radius_km'])
    for img_id, la, lo, r in zip(common, final_lat, final_lon, final_radius):
        w.writerow([img_id, f"{la:.6f}", f"{lo:.6f}", f"{r:.2f}"])

print(f"\nWrote {len(common)} rows to {OUTPUT}")
print(f"Radius stats: min={final_radius.min():.0f}, med={np.median(final_radius):.0f}, max={final_radius.max():.0f}")