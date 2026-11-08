"""
Weighted ensemble of adapter_v2_calibrated + finetuned_clip.
Both are 100% rules-compliant. Diverse feature perspectives.
"""
import csv
import numpy as np
import pandas as pd


SUBMISSIONS = [
    ('submission_adapter_v2_calibrated.csv', 0.65),   # our best safe
    ('submission_finetuned_clip.csv',        0.35),   # different perspective
]
OUTPUT = 'submission_safe_ensemble_v2.csv'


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


dfs = [(pd.read_csv(f).set_index('image_id'), w) for f, w in SUBMISSIONS]
common = dfs[0][0].index
for df, _ in dfs[1:]:
    common = common.intersection(df.index)
print(f"Matched: {len(common)}")

sum_xyz = np.zeros((len(common), 3))
sum_radius = np.zeros(len(common))
sum_weight = 0

for df, w in dfs:
    dfc = df.loc[common]
    xyz = latlon_to_xyz(dfc['pred_lat'].values, dfc['pred_lon'].values)
    sum_xyz += w * xyz
    sum_radius += w * dfc['pred_radius_km'].values
    sum_weight += w

sum_xyz /= np.linalg.norm(sum_xyz, axis=-1, keepdims=True)
final_lat, final_lon = xyz_to_latlon(sum_xyz)
final_radius = sum_radius / sum_weight

with open(OUTPUT, 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['image_id', 'pred_lat', 'pred_lon', 'pred_radius_km'])
    for img_id, la, lo, r in zip(common, final_lat, final_lon, final_radius):
        w.writerow([img_id, f"{la:.6f}", f"{lo:.6f}", f"{r:.2f}"])

print(f"\nWrote {len(common)} to {OUTPUT}")
print(f"Radius: med={np.median(final_radius):.0f}")