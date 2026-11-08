"""
Use admin1 classifier to snap coords toward correct state/province.
Much more granular than country → potentially bigger gain.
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


BASE_CSV      = 'submission_country_snap.csv'   # 51.19 baseline
ADMIN1_PATH   = 'models/admin1_classifier.pth'
TEST_DIR      = 'test_images_sampled'
OUTPUT_CSV    = 'submission_admin1_snap.csv'
BATCH_SIZE    = 32

CONF_THRESHOLD = 0.30    # admin1 is harder, lower threshold
SNAP_STRENGTH  = 0.25    # gentle since admin1 accuracy is 42%


class Admin1Classifier(nn.Module):
    def __init__(self, feat_dim=768, n_classes=288, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(feat_dim), nn.Dropout(dropout),
            nn.Linear(feat_dim, 768), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(768, 384), nn.GELU(), nn.Dropout(dropout * 0.5),
            nn.Linear(384, n_classes),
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

    # Load admin1 classifier
    print(f"\nLoading admin1 classifier...")
    ckpt = torch.load(ADMIN1_PATH, map_location=device, weights_only=False)
    label_list = ckpt['label_list']
    admin1_medians = ckpt['admin1_medians']
    n_classes = ckpt['n_classes']

    model = Admin1Classifier(768, n_classes, ckpt.get('dropout', 0.3))
    model.load_state_dict(ckpt['model_state_dict'])
    model.to(device).eval()

    print(f"  {n_classes} admin1 classes, val acc {ckpt['best_val_acc']:.1f}%")

    # CLIP encoder
    print("\nLoading CLIP encoder...")
    full = GeoCLIP()
    processor = full.image_encoder.image_processor
    clip_model = full.image_encoder.CLIP.to(device).eval()
    del full
    torch.cuda.empty_cache()

    # Get admin1 predictions for test
    print("\nRunning admin1 predictions...")
    filenames = sorted([f for f in os.listdir(TEST_DIR) if f.lower().endswith('.jpg')])
    dataset = TestDataset(filenames, TEST_DIR, processor)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)

    predicted_admin1 = {}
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
                    predicted_admin1[fnames[i]] = (
                        label_list[top_i[i, 0].item()],
                        float(top_p[i, 0].item())
                    )

    # Apply snap
    print("\nApplying admin1 snap...")
    n_confident = 0
    n_snapped = 0

    results = []
    for fname, row in base_df.iterrows():
        pred_lat = float(row['pred_lat'])
        pred_lon = float(row['pred_lon'])
        pred_radius = float(row['pred_radius_km'])

        if fname not in predicted_admin1:
            results.append({
                'image_id': fname,
                'pred_lat': pred_lat,
                'pred_lon': pred_lon,
                'pred_radius_km': pred_radius,
            })
            continue

        adm_label, adm_conf = predicted_admin1[fname]

        if adm_conf < CONF_THRESHOLD:
            results.append({
                'image_id': fname,
                'pred_lat': pred_lat,
                'pred_lon': pred_lon,
                'pred_radius_km': pred_radius,
            })
            continue

        n_confident += 1

        if adm_label == 'OTHER' or adm_label not in admin1_medians:
            results.append({
                'image_id': fname,
                'pred_lat': pred_lat,
                'pred_lon': pred_lon,
                'pred_radius_km': pred_radius,
            })
            continue

        target_lat, target_lon = admin1_medians[adm_label]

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

    print(f"\nConfident admin1 (>{CONF_THRESHOLD}): {n_confident}/{len(base_df)}")
    print(f"Snapped: {n_snapped}")
    print(f"Snap strength: {SNAP_STRENGTH}")
    print(f"Wrote {OUTPUT_CSV}")


if __name__ == '__main__':
    main()