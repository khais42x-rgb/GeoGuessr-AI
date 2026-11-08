"""
Take country prior ensemble (51.00) and add gentle coord snapping.
If country classifier is very confident but predicted coord is in wrong country,
pull the coord toward correct country's median training coord.
"""
import os
import csv
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
from PIL import Image
from geoclip import GeoCLIP
from torch.utils.data import Dataset, DataLoader
import reverse_geocoder as rg


BASE_CSV      = 'submission_country_prior_ensemble.csv'   # 51.00 baseline
COUNTRY_PATH  = 'models/country_classifier.pth'
TEST_DIR      = 'test_images_sampled'
OUTPUT_CSV    = 'submission_country_snap.csv'
TRAIN_CSV     = 'noised_dataset/ground_truth_coordinates.csv'
BATCH_SIZE    = 32

# When to snap
CONF_THRESHOLD = 0.50    # only snap if country conf > this
SNAP_STRENGTH  = 0.20    # 0=no snap, 1=full snap


class CountryClassifier(nn.Module):
    def __init__(self, feat_dim=768, n_countries=100, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(feat_dim), nn.Dropout(dropout),
            nn.Linear(feat_dim, 512), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(512, 256), nn.GELU(), nn.Dropout(dropout * 0.5),
            nn.Linear(256, n_countries),
        )
    def forward(self, x):
        return self.net(x)


class TestDataset(Dataset):
    def __init__(self, filenames, img_dir, processor):
        self.filenames = filenames
        self.img_dir = img_dir
        self.processor = processor
    def __len__(self):
        return len(self.filenames)
    def __getitem__(self, idx):
        fname = self.filenames[idx]
        try:
            image = Image.open(os.path.join(self.img_dir, fname)).convert('RGB')
            pv = self.processor(images=image, return_tensors="pt")["pixel_values"].squeeze(0)
            return pv, fname, True
        except Exception:
            return torch.zeros(3, 224, 224), fname, False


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
        float(np.degrees(np.arcsin(np.clip(xyz[..., 2], -1, 1)))),
        float(np.degrees(np.arctan2(xyz[..., 1], xyz[..., 0])))
    )


def main():
    device = torch.device('cuda')
    print(f"Device: {device}")

    # Load baseline predictions
    print(f"\nLoading base: {BASE_CSV}")
    base_df = pd.read_csv(BASE_CSV).set_index('image_id')
    print(f"  {len(base_df)} predictions")

    # Load country classifier
    print("\nLoading country classifier...")
    ckpt = torch.load(COUNTRY_PATH, map_location=device, weights_only=False)
    country_list = ckpt['country_list']
    model = CountryClassifier(768, ckpt['n_classes'], ckpt['dropout'])
    model.load_state_dict(ckpt['model_state_dict'])
    model.to(device).eval()

    # Compute country POPULATION-CENTER coords from training data
    # (median coord per country = "typical" location, better than raw centroid)
    print("\nComputing country median coords...")
    train_df = pd.read_csv(TRAIN_CSV)
    train_coords = [(row['latitude'], row['longitude']) for _, row in train_df.iterrows()]
    train_countries = [r['cc'] for r in rg.search(train_coords, mode=1)]
    train_df['country'] = train_countries

    country_median = {}
    for cc in country_list:
        subset = train_df[train_df['country'] == cc]
        if len(subset) >= 3:
            country_median[cc] = (subset['latitude'].median(),
                                    subset['longitude'].median())
    print(f"  Countries with median coords: {len(country_median)}")

    # CLIP encoder
    print("\nLoading CLIP encoder...")
    full = GeoCLIP()
    processor = full.image_encoder.image_processor
    clip_model = full.image_encoder.CLIP.to(device).eval()
    del full
    torch.cuda.empty_cache()

    # Get country predictions for test
    print("\nRunning country predictions on test...")
    filenames = sorted([f for f in os.listdir(TEST_DIR) if f.lower().endswith('.jpg')])
    dataset = TestDataset(filenames, TEST_DIR, processor)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)

    predicted_countries = {}
    with torch.no_grad():
        for pv, fnames, valid in loader:
            pv = pv.to(device, non_blocking=True)
            clip_out = clip_model.get_image_features(pixel_values=pv)
            feats = clip_out.image_embeds if hasattr(clip_out, 'image_embeds') else (
                clip_out.pooler_output if hasattr(clip_out, 'pooler_output') else clip_out)
            probs = F.softmax(model(feats), dim=-1)
            top_p, top_i = torch.topk(probs, k=1, dim=-1)
            for i in range(len(fnames)):
                if valid[i]:
                    predicted_countries[fnames[i]] = (
                        country_list[top_i[i, 0].item()],
                        float(top_p[i, 0].item())
                    )

    # Apply snap logic
    print("\nApplying coord snapping...")
    n_confident = 0
    n_wrong_country = 0
    n_snapped = 0

    results = []
    for fname, row in base_df.iterrows():
        pred_lat = float(row['pred_lat'])
        pred_lon = float(row['pred_lon'])
        pred_radius = float(row['pred_radius_km'])

        if fname not in predicted_countries:
            results.append({
                'image_id': fname,
                'pred_lat': pred_lat,
                'pred_lon': pred_lon,
                'pred_radius_km': pred_radius,
            })
            continue

        pc_country, pc_conf = predicted_countries[fname]

        if pc_conf < CONF_THRESHOLD:
            results.append({
                'image_id': fname,
                'pred_lat': pred_lat,
                'pred_lon': pred_lon,
                'pred_radius_km': pred_radius,
            })
            continue

        n_confident += 1

        # Check current coord's country
        try:
            cur_country = rg.search([(pred_lat, pred_lon)], mode=1)[0]['cc']
        except Exception:
            cur_country = 'XX'

        if cur_country == pc_country:
            # Already in correct country, no snap needed
            results.append({
                'image_id': fname,
                'pred_lat': pred_lat,
                'pred_lon': pred_lon,
                'pred_radius_km': pred_radius,
            })
            continue

        n_wrong_country += 1

        # Snap toward country median
        if pc_country not in country_median:
            results.append({
                'image_id': fname,
                'pred_lat': pred_lat,
                'pred_lon': pred_lon,
                'pred_radius_km': pred_radius,
            })
            continue

        target_lat, target_lon = country_median[pc_country]

        # Blend on sphere
        cur_xyz = latlon_to_xyz(pred_lat, pred_lon)
        tgt_xyz = latlon_to_xyz(target_lat, target_lon)
        new_xyz = (1 - SNAP_STRENGTH) * cur_xyz + SNAP_STRENGTH * tgt_xyz

        new_lat, new_lon = xyz_to_latlon(new_xyz)
        n_snapped += 1

        results.append({
            'image_id': fname,
            'pred_lat': new_lat,
            'pred_lon': new_lon,
            'pred_radius_km': pred_radius,
        })

    with open(OUTPUT_CSV, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['image_id', 'pred_lat', 'pred_lon', 'pred_radius_km'])
        for r in results:
            w.writerow([r['image_id'],
                        f"{r['pred_lat']:.6f}",
                        f"{r['pred_lon']:.6f}",
                        f"{r['pred_radius_km']:.2f}"])

    print(f"\n{'='*50}")
    print(f"Confident predictions (>{CONF_THRESHOLD}): {n_confident}/{len(base_df)}")
    print(f"Wrong country (potential snap): {n_wrong_country}")
    print(f"Actually snapped: {n_snapped}")
    print(f"Snap strength: {SNAP_STRENGTH}")
    print(f"\nWrote {OUTPUT_CSV}")


if __name__ == '__main__':
    main()