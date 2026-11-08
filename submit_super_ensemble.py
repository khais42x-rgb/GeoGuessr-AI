import csv
import numpy as np
import pandas as pd
import os


SUBMISSIONS = [
    ('submission_country_snap.csv', 0.60),          # 51.19 - best
    ('submission_country_prior.csv', 0.25),         # 50.98
    ('submission_country_prior_ensemble.csv', 0.15),# 51.00
]
OUTPUT = 'submission_super_ensemble.csv'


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


dfs = [(pd.read_csv(f).set_index('image_id'), w) for f, w in SUBMISSIONS if os.path.exists(f)]
common = dfs[0][0].index
for df, _ in dfs[1:]:
    common = common.intersection(df.index)

sum_xyz = np.zeros((len(common), 3))
sum_r = np.zeros(len(common))
sum_w = 0
for df, w in dfs:
    dfc = df.loc[common]
    xyz = latlon_to_xyz(dfc['pred_lat'].values, dfc['pred_lon'].values)
    sum_xyz += w * xyz
    sum_r += w * dfc['pred_radius_km'].values
    sum_w += w

sum_xyz /= np.linalg.norm(sum_xyz, axis=-1, keepdims=True)
lat, lon = xyz_to_latlon(sum_xyz)
radius = sum_r / sum_w

with open(OUTPUT, 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['image_id', 'pred_lat', 'pred_lon', 'pred_radius_km'])
    for img_id, la, lo, r in zip(common, lat, lon, radius):
        w.writerow([img_id, f'{la:.6f}', f'{lo:.6f}', f'{r:.2f}'])

print(f'Wrote {len(common)} to {OUTPUT}')