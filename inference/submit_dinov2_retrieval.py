"""
DINOv2 nearest-neighbor retrieval, then ensemble with best submission.
Uses DINOv2 features (different from CLIP) for diverse perspective.
"""
import os
import csv
import numpy as np
import pandas as pd


BASE_CSV     = 'submission_super_ensemble.csv'   # 51.52 baseline
TEST_FEATS   = 'models/dinov2_test_features.npz'
TRAIN_FEATS  = 'models/dinov2_train_features.npz'
OUTPUT_CSV   = 'submission_dinov2_retrieval.csv'
OUTPUT_ENS   = 'submission_dinov2_ensemble.csv'

TOP_K        = 5
TEMPERATURE  = 20     # softmax sharpness for weighting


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


def main():
    print("Loading test features...")
    test_data = np.load(TEST_FEATS, allow_pickle=True)
    test_feats = test_data['features']
    test_ids = test_data['image_ids']

    print("Loading train features...")
    train_data = np.load(TRAIN_FEATS, allow_pickle=True)
    train_feats = train_data['features']
    train_lats = train_data['lats']
    train_lons = train_data['lons']

    print(f"Test: {test_feats.shape}, Train: {train_feats.shape}")

    # Normalize for cosine similarity
    print("\nNormalizing features...")
    test_norm = test_feats / np.linalg.norm(test_feats, axis=1, keepdims=True)
    train_norm = train_feats / np.linalg.norm(train_feats, axis=1, keepdims=True)

    # Retrieval: for each test image, find top-K nearest train images
    print("\nRetrieval...")
    similarities = test_norm @ train_norm.T   # (500, 19002)

    top_k_indices = np.argpartition(-similarities, TOP_K, axis=1)[:, :TOP_K]

    # Precompute train XYZ
    train_xyz = latlon_to_xyz(train_lats, train_lons)

    # For each test image, weighted average of top-K coords
    predictions = []
    for i in range(len(test_feats)):
        indices = top_k_indices[i]
        sims = similarities[i, indices]

        # Softmax weighting
        exp_sims = np.exp(sims * TEMPERATURE)
        weights = exp_sims / exp_sims.sum()

        # Weighted XYZ average
        xyz = train_xyz[indices]   # (K, 3)
        xyz_avg = (weights[:, None] * xyz).sum(axis=0)
        xyz_avg = xyz_avg / np.linalg.norm(xyz_avg)

        pred_lat = float(np.degrees(np.arcsin(np.clip(xyz_avg[2], -1, 1))))
        pred_lon = float(np.degrees(np.arctan2(xyz_avg[1], xyz_avg[0])))

        # Radius from top-K spread
        top1_lat, top1_lon = train_lats[indices[0]], train_lons[indices[0]]
        spread = np.mean([
            haversine(top1_lat, top1_lon, train_lats[indices[k]], train_lons[indices[k]])
            for k in range(1, TOP_K)
        ])
        radius = float(max(100, min(3000, spread * 1.5)))

        predictions.append({
            'image_id': test_ids[i],
            'pred_lat': pred_lat,
            'pred_lon': pred_lon,
            'pred_radius_km': radius,
        })

    # Save pure retrieval submission
    with open(OUTPUT_CSV, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['image_id', 'pred_lat', 'pred_lon', 'pred_radius_km'])
        for p in predictions:
            w.writerow([p['image_id'], f"{p['pred_lat']:.6f}",
                        f"{p['pred_lon']:.6f}", f"{p['pred_radius_km']:.2f}"])
    print(f"\nRetrieval-only saved to {OUTPUT_CSV}")

    # ---- ENSEMBLE with base (heavy weight on base) ----
    print("\nEnsembling with base submission...")
    base_df = pd.read_csv(BASE_CSV).set_index('image_id')
    ret_df = pd.DataFrame(predictions).set_index('image_id')

    # Ensure image_ids match (add .jpg if needed)
    if not ret_df.index[0].endswith('.jpg'):
        ret_df.index = ret_df.index + '.jpg'

    common = base_df.index.intersection(ret_df.index)
    print(f"Matched: {len(common)}")

    # 85% base, 15% retrieval (retrieval alone usually mediocre)
    W_BASE = 0.85
    W_RET = 0.15

    base_c = base_df.loc[common]
    ret_c = ret_df.loc[common]

    xyz_base = latlon_to_xyz(base_c['pred_lat'].values, base_c['pred_lon'].values)
    xyz_ret = latlon_to_xyz(ret_c['pred_lat'].values, ret_c['pred_lon'].values)
    xyz_ens = W_BASE * xyz_base + W_RET * xyz_ret
    xyz_ens = xyz_ens / np.linalg.norm(xyz_ens, axis=-1, keepdims=True)

    lat_ens, lon_ens = xyz_to_latlon(xyz_ens)
    radius_ens = W_BASE * base_c['pred_radius_km'].values + W_RET * ret_c['pred_radius_km'].values

    with open(OUTPUT_ENS, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['image_id', 'pred_lat', 'pred_lon', 'pred_radius_km'])
        for img_id, la, lo, r in zip(common, lat_ens, lon_ens, radius_ens):
            w.writerow([img_id, f"{la:.6f}", f"{lo:.6f}", f"{r:.2f}"])

    print(f"Ensemble saved to {OUTPUT_ENS}")


if __name__ == '__main__':
    main()
