"""
sweep_ensemble.py - Try multiple ensemble configurations at once
"""
import csv
import numpy as np
import pandas as pd

ZEROSHOT_CSV = 'submission_geoclip.csv'
ADAPTER_CSV  = 'submission_adapter_v2.csv'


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


zs = pd.read_csv(ZEROSHOT_CSV).set_index('image_id')
ad = pd.read_csv(ADAPTER_CSV).set_index('image_id')
j = zs.join(ad, lsuffix='_zs', rsuffix='_ad', how='inner')

dist = haversine(
    j['pred_lat_zs'].values, j['pred_lon_zs'].values,
    j['pred_lat_ad'].values, j['pred_lon_ad'].values
)

xyz_zs = latlon_to_xyz(j['pred_lat_zs'].values, j['pred_lon_zs'].values)
xyz_ad = latlon_to_xyz(j['pred_lat_ad'].values, j['pred_lon_ad'].values)


# Try multiple configurations
configs = [
    {'w_zs': 0.80, 'w_ad': 0.20, 'thresh': 800,  'name': 'v4_w20_t800'},
    {'w_zs': 0.75, 'w_ad': 0.25, 'thresh': 800,  'name': 'v4_w25_t800'},
    {'w_zs': 0.85, 'w_ad': 0.15, 'thresh': 1200, 'name': 'v4_w15_t1200'},
    {'w_zs': 0.80, 'w_ad': 0.20, 'thresh': 1200, 'name': 'v4_w20_t1200'},
    {'w_zs': 0.70, 'w_ad': 0.30, 'thresh': 500,  'name': 'v4_w30_t500'},
]

for cfg in configs:
    agree_mask = dist < cfg['thresh']
    blended = cfg['w_zs'] * xyz_zs + cfg['w_ad'] * xyz_ad
    blended = blended / np.linalg.norm(blended, axis=-1, keepdims=True)
    final_xyz = np.where(agree_mask[:, None], blended, xyz_zs)
    final_xyz = final_xyz / np.linalg.norm(final_xyz, axis=-1, keepdims=True)

    r_zs = j['pred_radius_km_zs'].values
    r_ad = j['pred_radius_km_ad'].values
    r_agree = 0.5 * np.minimum(r_zs, r_ad) + 0.5 * (cfg['w_zs'] * r_zs + cfg['w_ad'] * r_ad)
    r_disagree = r_zs * 1.1
    r_final = np.where(agree_mask, r_agree, r_disagree)
    r_final = np.clip(r_final, 50.0, 5000.0)

    ens_lat, ens_lon = xyz_to_latlon(final_xyz)

    out_file = f"submission_{cfg['name']}.csv"
    with open(out_file, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['image_id', 'pred_lat', 'pred_lon', 'pred_radius_km'])
        for img_id, la, lo, r in zip(j.index, ens_lat, ens_lon, r_final):
            w.writerow([img_id, f"{la:.6f}", f"{lo:.6f}", f"{r:.2f}"])

    n_agree = int(agree_mask.sum())
    print(f"{cfg['name']:<25} | zs={cfg['w_zs']:.2f} ad={cfg['w_ad']:.2f} "
          f"thresh={cfg['thresh']:>4} | agree={n_agree}/500 | saved {out_file}")

print("\nUpload the ones you want to test. Recommended: v4_w20_t800 first.")