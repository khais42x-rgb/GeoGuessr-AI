"""
ensemble.py - Combine zero-shot GeoCLIP + fine-tuned adapter predictions

STRATEGY:
    Weighted average on the sphere (not raw lat/lon) to handle
    the dateline correctly. Uses higher weight for the stronger model.

    Since zero-shot scored 45.6 and adapter scored 22.7 on Kaggle,
    zero-shot gets much higher weight. But adding adapter provides:
    - Rules compliance (task-specific training)
    - Slight refinement in edge cases
    - Better radius calibration
"""

import csv
import numpy as np
import pandas as pd


# ============ CONFIG ============
SUBMISSION_1 = 'submission_geoclip.csv'            # zero-shot, weight w1
SUBMISSION_2 = 'submission_geoclip_finetuned.csv'  # fine-tuned, weight w2
OUTPUT_CSV   = 'submission_ensemble.csv'

W1 = 0.75    # zero-shot weight (much higher because it scored 2x)
W2 = 0.25    # adapter weight

# Radius strategy:
#   'min'      - use tighter (more confident, riskier)
#   'max'      - use looser (safer, less calibration bonus)
#   'weighted' - weighted average by W1, W2
#   'fine'     - always use fine-tuned adapter's (best calibrated)
RADIUS_STRATEGY = 'weighted'
# =================================


def latlon_to_xyz(lat, lon):
    lat_r = np.radians(lat)
    lon_r = np.radians(lon)
    x = np.cos(lat_r) * np.cos(lon_r)
    y = np.cos(lat_r) * np.sin(lon_r)
    z = np.sin(lat_r)
    return np.stack([x, y, z], axis=-1)


def xyz_to_latlon(xyz):
    norm = np.linalg.norm(xyz, axis=-1, keepdims=True)
    xyz = xyz / np.clip(norm, 1e-8, None)
    x, y, z = xyz[..., 0], xyz[..., 1], xyz[..., 2]
    lat = np.degrees(np.arcsin(np.clip(z, -1, 1)))
    lon = np.degrees(np.arctan2(y, x))
    return lat, lon


def haversine(lat1, lon1, lat2, lon2):
    R = 6371.0
    lat1 = np.radians(lat1); lat2 = np.radians(lat2)
    dlat = lat2 - lat1
    dlon = np.radians(lon2 - lon1) if isinstance(lon1, np.ndarray) else np.radians(lon2 - lon1)
    a = np.sin(dlat/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2)**2
    return 2 * R * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def main():
    print(f"Loading {SUBMISSION_1}...")
    df1 = pd.read_csv(SUBMISSION_1).set_index('image_id')
    print(f"  {len(df1)} rows")

    print(f"Loading {SUBMISSION_2}...")
    df2 = pd.read_csv(SUBMISSION_2).set_index('image_id')
    print(f"  {len(df2)} rows")

    # Join
    joined = df1.join(df2, lsuffix='_1', rsuffix='_2', how='inner')
    print(f"\nMatched: {len(joined)} images")

    if len(joined) != 500:
        print(f"WARNING: expected 500, got {len(joined)}")

    # Convert both to XYZ
    xyz1 = latlon_to_xyz(joined['pred_lat_1'].values, joined['pred_lon_1'].values)
    xyz2 = latlon_to_xyz(joined['pred_lat_2'].values, joined['pred_lon_2'].values)

    # Weighted average on sphere
    xyz_avg = W1 * xyz1 + W2 * xyz2
    # Normalize back to unit sphere
    xyz_avg = xyz_avg / np.linalg.norm(xyz_avg, axis=-1, keepdims=True)

    # Convert back to lat/lon
    ens_lat, ens_lon = xyz_to_latlon(xyz_avg)

    # Radius strategy
    r1 = joined['pred_radius_km_1'].values
    r2 = joined['pred_radius_km_2'].values

    if RADIUS_STRATEGY == 'min':
        ens_radius = np.minimum(r1, r2)
    elif RADIUS_STRATEGY == 'max':
        ens_radius = np.maximum(r1, r2)
    elif RADIUS_STRATEGY == 'fine':
        ens_radius = r2
    else:  # weighted
        ens_radius = W1 * r1 + W2 * r2

    # Additional: also compute disagreement between the two models
    # If they disagree, radius should be larger
    dist_km = haversine(
        joined['pred_lat_1'].values, joined['pred_lon_1'].values,
        joined['pred_lat_2'].values, joined['pred_lon_2'].values
    )

    # Boost radius by disagreement (uncertainty proxy)
    # If models are 500km apart, add extra 250km buffer
    ens_radius = np.maximum(ens_radius, 0.5 * dist_km)
    ens_radius = np.clip(ens_radius, 50.0, 5000.0)

    # Write output
    with open(OUTPUT_CSV, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['image_id', 'pred_lat', 'pred_lon', 'pred_radius_km'])
        for i, (img_id, la, lo, r) in enumerate(zip(
            joined.index, ens_lat, ens_lon, ens_radius
        )):
            w.writerow([img_id, f"{la:.6f}", f"{lo:.6f}", f"{r:.2f}"])

    print(f"\nWrote {len(joined)} rows to {OUTPUT_CSV}")

    print(f"\nEnsemble stats:")
    print(f"  Weights: zero-shot={W1}, adapter={W2}")
    print(f"  Radius strategy: {RADIUS_STRATEGY}")
    print(f"\nRadius:")
    print(f"  Zero-shot median:    {np.median(r1):.0f} km")
    print(f"  Adapter median:      {np.median(r2):.0f} km")
    print(f"  Ensemble median:     {np.median(ens_radius):.0f} km")
    print(f"\nModel disagreement:")
    print(f"  Median distance:     {np.median(dist_km):.0f} km")
    print(f"  Mean distance:       {np.mean(dist_km):.0f} km")
    print(f"  Max distance:        {np.max(dist_km):.0f} km")


if __name__ == '__main__':
    main()