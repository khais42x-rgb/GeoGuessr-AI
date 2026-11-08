"""
Train country classifier on FULL 269k CLIP features (internal + external).
Better classifier → better country prior in submissions.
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
import reverse_geocoder as rg


INT_FEATURES = 'models/geoclip_train_features.npz'
EXT_FEATURES = 'models/openclip_external_features.npz'
SAVE_PATH    = 'models/country_classifier_v2.pth'

EPOCHS = 25
BATCH_SIZE = 512
LR = 8e-4
WEIGHT_DECAY = 5e-4
DROPOUT = 0.3
MIN_SAMPLES = 30


class FeatureDataset(Dataset):
    def __init__(self, features, labels):
        self.features = torch.from_numpy(features).float()
        self.labels = torch.from_numpy(labels).long()
    def __len__(self):
        return len(self.features)
    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]


class CountryClassifierV2(nn.Module):
    def __init__(self, feat_dim=768, n_countries=100, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(feat_dim), nn.Dropout(dropout),
            nn.Linear(feat_dim, 768), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(768, 384), nn.GELU(), nn.Dropout(dropout * 0.5),
            nn.Linear(384, n_countries),
        )
    def forward(self, x):
        return self.net(x)


def main():
    device = torch.device('cuda')
    print(f"Device: {device}")

    print("\nLoading features...")
    int_data = np.load(INT_FEATURES, allow_pickle=True)
    ext_data = np.load(EXT_FEATURES, allow_pickle=True)
    features = np.concatenate([int_data['features'], ext_data['features']]).astype(np.float32)
    lats = np.concatenate([int_data['lats'], ext_data['lats']])
    lons = np.concatenate([int_data['lons'], ext_data['lons']])
    print(f"  Combined: {features.shape}")

    print("\nReverse geocoding...")
    coords = list(zip(lats, lons))
    results = rg.search(coords, mode=1)
    countries = np.array([r['cc'] for r in results])

    unique_c, counts_c = np.unique(countries, return_counts=True)
    common = set(unique_c[counts_c >= MIN_SAMPLES])
    print(f"  Countries with >= {MIN_SAMPLES} samples: {len(common)}")

    countries = np.array([c if c in common else 'OTHER' for c in countries])
    country_list = sorted(np.unique(countries))
    country_to_idx = {c: i for i, c in enumerate(country_list)}
    labels = np.array([country_to_idx[c] for c in countries])
    n_classes = len(country_list)
    print(f"  Final classes: {n_classes}")

    # Country median coords
    country_medians = {}
    for c in country_list:
        mask = countries == c
        if mask.sum() > 0:
            country_medians[c] = (float(np.median(lats[mask])), float(np.median(lons[mask])))

    train_idx, val_idx = train_test_split(
        np.arange(len(features)), test_size=0.10, random_state=42, stratify=labels
    )

    train_ds = FeatureDataset(features[train_idx], labels[train_idx])
    val_ds = FeatureDataset(features[val_idx], labels[val_idx])

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)

    print(f"\nTrain: {len(train_ds)}, Val: {len(val_ds)}")

    model = CountryClassifierV2(768, n_classes, DROPOUT).to(device)
    print(f"Params: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=LR, epochs=EPOCHS,
        steps_per_epoch=len(train_loader), pct_start=0.1
    )

    print("\n" + "="*50)
    print("TRAINING COUNTRY CLASSIFIER V2 (269k data)")
    print("="*50)

    best_acc = 0
    best_state = None

    for epoch in range(1, EPOCHS + 1):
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

        model.eval()
        val_correct = 0; val_seen = 0; top5 = 0
        with torch.no_grad():
            for feats, labs in val_loader:
                feats = feats.to(device); labs = labs.to(device)
                logits = model(feats)
                val_correct += (logits.argmax(1) == labs).sum().item()
                top5_pred = logits.topk(5, dim=-1).indices
                top5 += (top5_pred == labs.unsqueeze(1)).any(dim=1).sum().item()
                val_seen += feats.size(0)
        val_acc = val_correct / val_seen * 100
        top5_acc = top5 / val_seen * 100

        print(f"E{epoch:2d} | tr {train_acc:5.2f}% | val {val_acc:5.2f}% | top5 {top5_acc:5.2f}%")

        if val_acc > best_acc:
            best_acc = val_acc
            best_state = {
                'model_state_dict': model.state_dict(),
                'country_list': country_list,
                'country_medians': country_medians,
                'n_classes': n_classes,
                'dropout': DROPOUT,
                'best_val_acc': best_acc,
                'top5_acc': top5_acc,
            }

    torch.save(best_state, SAVE_PATH)
    print(f"\nDone! Best val acc: {best_acc:.2f}% (top5: {best_state['top5_acc']:.2f}%)")
    print(f"Saved: {SAVE_PATH}")


if __name__ == '__main__':
    main()