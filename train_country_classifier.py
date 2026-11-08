"""
train_country_classifier.py - Predict country from GeoCLIP features
Adds country classification as auxiliary signal for scoring bonus.
"""

import os
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split


# ============ CONFIG ============
FEATURES_FILE = 'models/geoclip_train_features.npz'    # original (not augmented)
COUNTRIES_FILE = 'models/train_countries.npz'
SAVE_PATH     = 'models/country_classifier.pth'

EPOCHS        = 30
BATCH_SIZE    = 512
LR            = 1e-3
WEIGHT_DECAY  = 5e-4
DROPOUT       = 0.3

# Countries with < MIN_SAMPLES will be merged into "OTHER" class
# (too few samples to learn from)
MIN_SAMPLES   = 20
# =================================


class FeatureDataset(Dataset):
    def __init__(self, features, labels):
        self.features = torch.from_numpy(features).float()
        self.labels = torch.from_numpy(labels).long()

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]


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


def main():
    os.makedirs('models', exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # ---- Load features and countries ----
    print("\nLoading features...")
    feat_data = np.load(FEATURES_FILE, allow_pickle=True)
    features = feat_data['features']
    feat_ids = feat_data['image_ids']
    print(f"  Features: {features.shape}")

    print("\nLoading countries...")
    country_data = np.load(COUNTRIES_FILE, allow_pickle=True)
    country_ids = country_data['image_ids']
    countries = country_data['countries']
    lats = country_data['lats']
    lons = country_data['lons']
    print(f"  Countries: {len(countries)}")

    # ---- Align features with countries (both have image_ids) ----
    print("\nAligning features to countries by image_id...")
    id_to_country = dict(zip(country_ids, countries))
    id_to_latlon  = dict(zip(country_ids, zip(lats, lons)))

    aligned_countries = np.array([id_to_country.get(str(i), 'XX') for i in feat_ids])
    print(f"  Aligned: {len(aligned_countries)}")

    # ---- Filter rare countries (merge into OTHER) ----
    unique_c, counts_c = np.unique(aligned_countries, return_counts=True)
    common = set(unique_c[counts_c >= MIN_SAMPLES])
    print(f"\n  Countries with >= {MIN_SAMPLES} samples: {len(common)}")
    print(f"  Countries with < {MIN_SAMPLES} samples (merged into OTHER): {len(unique_c) - len(common)}")

    aligned_countries = np.array([c if c in common else 'OTHER' for c in aligned_countries])

    # ---- Encode countries to integers ----
    country_list = sorted(np.unique(aligned_countries))
    country_to_idx = {c: i for i, c in enumerate(country_list)}
    labels = np.array([country_to_idx[c] for c in aligned_countries])

    n_classes = len(country_list)
    print(f"\n  Final: {n_classes} country classes")

    # ---- Compute per-country centroid coordinates (used for coord snapping) ----
    country_centroids = {}
    for c in country_list:
        mask = aligned_countries == c
        if mask.sum() > 0:
            country_centroids[c] = (
                float(np.mean([lats[i] for i in range(len(lats)) if aligned_countries[i] == c])),
                float(np.mean([lons[i] for i in range(len(lons)) if aligned_countries[i] == c]))
            )

    # ---- Split ----
    train_idx, val_idx = train_test_split(
        np.arange(len(features)),
        test_size=0.15,
        random_state=42,
        stratify=labels
    )

    train_ds = FeatureDataset(features[train_idx], labels[train_idx])
    val_ds   = FeatureDataset(features[val_idx],   labels[val_idx])

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=0, pin_memory=True)
    val_loader   = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=0, pin_memory=True)

    print(f"\n  Train: {len(train_ds)}   Val: {len(val_ds)}")

    # ---- Model ----
    model = CountryClassifier(768, n_classes, DROPOUT).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=LR, epochs=EPOCHS,
        steps_per_epoch=len(train_loader), pct_start=0.1
    )

    print(f"\nModel params: {sum(p.numel() for p in model.parameters()):,}")

    # ---- Train ----
    print("\n" + "="*50)
    print("TRAINING COUNTRY CLASSIFIER")
    print("="*50)

    best_val_acc = 0
    best_state = None

    for epoch in range(1, EPOCHS + 1):
        # Train
        model.train()
        total_loss = 0
        correct = 0
        seen = 0

        for feats, labs in train_loader:
            feats = feats.to(device, non_blocking=True)
            labs = labs.to(device, non_blocking=True)

            logits = model(feats)
            loss = F.cross_entropy(logits, labs, label_smoothing=0.1)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            total_loss += loss.item()
            correct += (logits.argmax(1) == labs).sum().item()
            seen += feats.size(0)

        train_loss = total_loss / len(train_loader)
        train_acc = correct / seen * 100

        # Validate
        model.eval()
        val_correct = 0
        val_seen = 0
        top5_correct = 0

        with torch.no_grad():
            for feats, labs in val_loader:
                feats = feats.to(device, non_blocking=True)
                labs = labs.to(device, non_blocking=True)
                logits = model(feats)
                val_correct += (logits.argmax(1) == labs).sum().item()
                # Top-5 accuracy
                top5 = logits.topk(5, dim=-1).indices
                top5_correct += (top5 == labs.unsqueeze(1)).any(dim=1).sum().item()
                val_seen += feats.size(0)

        val_acc = val_correct / val_seen * 100
        top5_acc = top5_correct / val_seen * 100

        gap = train_acc - val_acc
        print(f"E{epoch:2d}/{EPOCHS} | loss {train_loss:.4f} | "
              f"tr_acc {train_acc:5.2f}% | val_acc {val_acc:5.2f}% | "
              f"top5 {top5_acc:5.2f}% | gap {gap:+5.1f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {
                'model_state_dict': model.state_dict(),
                'country_list': country_list,
                'country_centroids': country_centroids,
                'n_classes': n_classes,
                'dropout': DROPOUT,
                'best_val_acc': best_val_acc,
                'top5_acc': top5_acc,
                'epoch': epoch,
            }

    torch.save(best_state, SAVE_PATH)
    print(f"\n{'='*50}")
    print(f"Done! Best val country accuracy: {best_val_acc:.2f}%")
    print(f"Top-5 accuracy: {best_state['top5_acc']:.2f}%")
    print(f"Saved to: {SAVE_PATH}")


if __name__ == '__main__':
    main()