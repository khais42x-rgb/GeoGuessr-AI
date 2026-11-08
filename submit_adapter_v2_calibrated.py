"""
Improve adapter v2 by using country classifier for radius calibration.
Coordinates unchanged. Radius: tighter when country confidence high.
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


BASE_CSV      = 'submission_adapter_v2.csv'
COUNTRY_PATH  = 'models/country_classifier.pth'
TEST_DIR      = 'test_images_sampled'
OUTPUT_CSV    = 'submission_adapter_v2_calibrated.csv'
BATCH_SIZE    = 32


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


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # Load base
    base_df = pd.read_csv(BASE_CSV).set_index('image_id')
    print(f"\nBase: {len(base_df)} rows")
    print(f"Original radius: median={base_df['pred_radius_km'].median():.0f}")

    # Load country classifier
    print(f"\nLoading country classifier...")
    ckpt = torch.load(COUNTRY_PATH, map_location=device, weights_only=False)
    model = CountryClassifier(768, ckpt['n_classes'], ckpt['dropout'])
    model.load_state_dict(ckpt['model_state_dict'])
    model.to(device).eval()

    # Load CLIP for feature extraction
    print("Loading CLIP encoder...")
    full = GeoCLIP()
    processor = full.image_encoder.image_processor
    clip_model = full.image_encoder.CLIP.to(device).eval()
    del full
    torch.cuda.empty_cache()

    # Extract features and get country confidences
    filenames = sorted([f for f in os.listdir(TEST_DIR) if f.lower().endswith('.jpg')])
    dataset = TestDataset(filenames, TEST_DIR, processor)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False,
                        num_workers=0, pin_memory=True)

    print("\nComputing country confidences...")
    confidences = {}
    with torch.no_grad():
        for pv, fnames, valid in loader:
            pv = pv.to(device, non_blocking=True)
            clip_out = clip_model.get_image_features(pixel_values=pv)
            if hasattr(clip_out, 'image_embeds'):
                feats = clip_out.image_embeds
            elif hasattr(clip_out, 'pooler_output'):
                feats = clip_out.pooler_output
            else:
                feats = clip_out
            logits = model(feats)
            probs = F.softmax(logits, dim=-1)
            top_p = probs.max(dim=-1).values
            for i in range(len(fnames)):
                if valid[i]:
                    confidences[fnames[i]] = float(top_p[i].item())

    print(f"  Got confidence for {len(confidences)} images")

    # Adjust radius based on country confidence
    # High confidence (>0.7) → shrink radius (more accurate)
    # Medium (0.4-0.7) → keep as is
    # Low (<0.4) → expand slightly (less certain)
    n_shrink, n_keep, n_expand = 0, 0, 0
    results = []
    for fname, row in base_df.iterrows():
        conf = confidences.get(fname, 0.5)
        orig_r = float(row['pred_radius_km'])

        if conf > 0.7:
            new_r = orig_r * 0.65  # shrink 35%
            n_shrink += 1
        elif conf > 0.4:
            new_r = orig_r * 0.90  # slight shrink
            n_keep += 1
        else:
            new_r = orig_r * 1.15  # expand 15%
            n_expand += 1

        new_r = np.clip(new_r, 50.0, 5000.0)

        results.append({
            'image_id': fname,
            'pred_lat': row['pred_lat'],
            'pred_lon': row['pred_lon'],
            'pred_radius_km': new_r,
        })

    # Write
    with open(OUTPUT_CSV, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['image_id', 'pred_lat', 'pred_lon', 'pred_radius_km'])
        for r in results:
            w.writerow([r['image_id'], f"{r['pred_lat']:.6f}",
                        f"{r['pred_lon']:.6f}", f"{r['pred_radius_km']:.2f}"])

    new_radii = np.array([r['pred_radius_km'] for r in results])
    print(f"\nStats:")
    print(f"  Shrunk (conf>0.7): {n_shrink}")
    print(f"  Slight shrink (0.4-0.7): {n_keep}")
    print(f"  Expanded (<0.4): {n_expand}")
    print(f"\nNew radius: median={np.median(new_radii):.0f}")
    print(f"Wrote {len(results)} rows to {OUTPUT_CSV}")


if __name__ == '__main__':
    main()