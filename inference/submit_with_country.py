"""
submit_with_country.py - Ensemble predictions with country-based coordinate snapping.

STRATEGY:
    1. Run ensemble to get coordinates (same as v4_w20_t800)
    2. Predict country with our classifier
    3. If country confident AND prediction isn't in that country → snap toward centroid
    4. This should trigger Kaggle's country bonus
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


# ============ CONFIG ============
TEST_DIR         = 'test_images_sampled'
ADAPTER_PATH     = 'models/geoclip_adapter_v2.pth'
COUNTRY_PATH     = 'models/country_classifier.pth'
BASE_ENSEMBLE    = 'submission_v4_w20_t800.csv'   # our current best (46.35)
OUTPUT_CSV       = 'submission_with_country.csv'

BATCH_SIZE       = 32

# Country snapping parameters
COUNTRY_CONFIDENCE_THRESH = 0.60   # only snap if country prob > 60%
SNAP_STRENGTH             = 0.4    # how much to move toward centroid (0=none, 1=fully)
# =================================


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


class CountryClassifier(nn.Module):
    def __init__(self, feat_dim=768, n_countries=100, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Dropout(dropout),
            nn.Linear(feat_dim, 512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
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


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # ---- Load base ensemble predictions ----
    print(f"\nLoading base ensemble: {BASE_ENSEMBLE}")
    base_df = pd.read_csv(BASE_ENSEMBLE).set_index('image_id')
    print(f"  {len(base_df)} predictions")

    # ---- Load country classifier ----
    print(f"\nLoading country classifier: {COUNTRY_PATH}")
    country_ckpt = torch.load(COUNTRY_PATH, map_location=device, weights_only=False)
    country_list = country_ckpt['country_list']
    country_centroids = country_ckpt['country_centroids']
    n_countries = country_ckpt['n_classes']

    country_model = CountryClassifier(768, n_countries, country_ckpt['dropout'])
    country_model.load_state_dict(country_ckpt['model_state_dict'])
    country_model.to(device).eval()
    print(f"  {n_countries} countries")
    print(f"  Val acc: {country_ckpt['best_val_acc']:.1f}%")

    # ---- Load GeoCLIP encoder (for extracting test features) ----
    print("\nLoading GeoCLIP encoder...")
    full_model = GeoCLIP()
    processor = full_model.image_encoder.image_processor
    clip_model = full_model.image_encoder.CLIP.to(device).eval()
    del full_model
    torch.cuda.empty_cache()
    print("Ready!")

    # ---- Extract features for test images & predict countries ----
    filenames = sorted([f for f in os.listdir(TEST_DIR) if f.lower().endswith('.jpg')])
    print(f"\nProcessing {len(filenames)} test images...")

    dataset = TestDataset(filenames, TEST_DIR, processor)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False,
                        num_workers=0, pin_memory=True)

    predicted_countries = {}   # fname -> (country_code, confidence)
    t0 = time.time()

    with torch.no_grad():
        for batch_idx, (pv, fnames, valid) in enumerate(loader):
            pv = pv.to(device, non_blocking=True)

            clip_out = clip_model.get_image_features(pixel_values=pv)
            if hasattr(clip_out, 'image_embeds'):
                feats = clip_out.image_embeds
            elif hasattr(clip_out, 'pooler_output'):
                feats = clip_out.pooler_output
            else:
                feats = clip_out

            # Country prediction
            country_logits = country_model(feats)
            country_probs = F.softmax(country_logits, dim=-1)
            top_p, top_i = torch.topk(country_probs, k=1, dim=-1)

            for i in range(len(fnames)):
                if valid[i]:
                    predicted_countries[fnames[i]] = (
                        country_list[top_i[i, 0].item()],
                        float(top_p[i, 0].item())
                    )

            if (batch_idx + 1) % 5 == 0:
                print(f"  {len(predicted_countries)}/{len(filenames)} | {time.time()-t0:.0f}s")

    # ---- Verify predicted country for each image, snap if needed ----
    print("\nApplying country snapping...")
    n_confident = 0
    n_snapped = 0
    n_already_correct = 0

    results = []
    for fname, row in base_df.iterrows():
        pred_lat = float(row['pred_lat'])
        pred_lon = float(row['pred_lon'])
        pred_radius = float(row['pred_radius_km'])

        # Check predicted country of current coords
        if fname not in predicted_countries:
            # No prediction, keep as-is
            results.append({
                'image_id': fname,
                'pred_lat': pred_lat,
                'pred_lon': pred_lon,
                'pred_radius_km': pred_radius,
            })
            continue

        predicted_country, confidence = predicted_countries[fname]

        # If not confident, don't snap
        if confidence < COUNTRY_CONFIDENCE_THRESH:
            results.append({
                'image_id': fname,
                'pred_lat': pred_lat,
                'pred_lon': pred_lon,
                'pred_radius_km': pred_radius,
            })
            continue

        n_confident += 1

        # Check if current coord is already in predicted country
        try:
            coord_country = rg.search([(pred_lat, pred_lon)], mode=1)[0]['cc']
        except Exception:
            coord_country = 'XX'

        if coord_country == predicted_country:
            # Already in correct country - keep as is
            n_already_correct += 1
            results.append({
                'image_id': fname,
                'pred_lat': pred_lat,
                'pred_lon': pred_lon,
                'pred_radius_km': pred_radius,
            })
            continue

        # Snap toward country centroid
        if predicted_country not in country_centroids:
            # No centroid available
            results.append({
                'image_id': fname,
                'pred_lat': pred_lat,
                'pred_lon': pred_lon,
                'pred_radius_km': pred_radius,
            })
            continue

        centroid_lat, centroid_lon = country_centroids[predicted_country]

        # Blend on sphere
        cur_xyz = latlon_to_xyz(pred_lat, pred_lon)
        cnt_xyz = latlon_to_xyz(centroid_lat, centroid_lon)
        new_xyz = (1 - SNAP_STRENGTH) * cur_xyz + SNAP_STRENGTH * cnt_xyz

        new_lat, new_lon = xyz_to_latlon(new_xyz)
        n_snapped += 1

        results.append({
            'image_id': fname,
            'pred_lat': new_lat,
            'pred_lon': new_lon,
            'pred_radius_km': pred_radius,
        })

    # ---- Write CSV ----
    with open(OUTPUT_CSV, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['image_id', 'pred_lat', 'pred_lon', 'pred_radius_km'])
        for r in results:
            w.writerow([r['image_id'],
                        f"{r['pred_lat']:.6f}",
                        f"{r['pred_lon']:.6f}",
                        f"{r['pred_radius_km']:.2f}"])

    print(f"\n{'='*50}")
    print(f"Stats:")
    print(f"  Confident country predictions (>={COUNTRY_CONFIDENCE_THRESH:.0%}): {n_confident}/{len(base_df)}")
    print(f"  Already in correct country: {n_already_correct}")
    print(f"  Snapped toward country centroid: {n_snapped}")
    print(f"  Snap strength: {SNAP_STRENGTH}")
    print(f"\nWrote {len(results)} rows to {OUTPUT_CSV}")


if __name__ == '__main__':
    main()