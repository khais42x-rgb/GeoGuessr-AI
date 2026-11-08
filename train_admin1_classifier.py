"""
Train admin1 (state/province) classifier from precomputed CLIP features.
More granular than country — could add stronger prior.
"""
import os
import time
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
import reverse_geocoder as rg


FEATURES_FILE = 'models/geoclip_train_features.npz'
COUNTRIES_FILE = 'models/train_countries.npz'
SAVE_PATH = 'models/admin1_classifier.pth'

EPOCHS = 25
BATCH_SIZE = 512
LR = 1e-3
WEIGHT_DECAY = 5e-4
DROPOUT = 0.3
MIN_SAMPLES = 15


class FeatureDataset(Dataset):
    def __init__(self, features, labels):
        self.features = torch.from_numpy(features).float()
        self.labels = torch.from_numpy(labels).long()
    def __len__(self):
        return len(self.features)
    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]


class Admin1Classifier(nn.Module):
    def __init__(self, feat_dim=768, n_classes=500, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(feat_dim), nn.Dropout(dropout),
            nn.Linear(feat_dim, 768), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(768, 384), nn.GELU(), nn.Dropout(dropout * 0.5),
            nn.Linear(384, n_classes),
        )
    def forward(self, x):
        return self.net(x)


def main():
    device = torch.device('cuda')
    print(f"Device: {device}")

    # Load features
    print("\nLoading features...")
    feat_data = np.load(FEATURES_FILE, allow_pickle=True)
    features = feat_data['features']
    feat_ids = feat_data['image_ids']
    lats = feat_data['lats']
    lons = feat_data['lons']
    print(f"  Features: {features.shape}")

    # Get admin1 (state) for each coordinate
    print("\nReverse geocoding (with admin1 info)...")
    coords = list(zip(lats, lons))
    results = rg.search(coords, mode=1)

    # admin1 examples: California, Bavaria, Ontario, Chatham Islands
    admin1_labels = []
    for r in results:
        admin1 = r.get('admin1', '') or ''
        cc = r.get('cc', 'XX')
        # Combine country + admin1 for uniqueness
        label = f"{cc}_{admin1}" if admin1 else cc
        admin1_labels.append(label)

    # Filter rare admin1s
    unique_labels, counts = np.unique(admin1_labels, return_counts=True)
    common_labels = set(unique_labels[counts >= MIN_SAMPLES])
    print(f"  Unique admin1: {len(unique_labels)}")
    print(f"  With >= {MIN_SAMPLES} samples: {len(common_labels)}")

    admin1_labels = np.array([
        lab if lab in common_labels else 'OTHER' for lab in admin1_labels
    ])

    label_list = sorted(np.unique(admin1_labels))
    label_to_idx = {l: i for i, l in enumerate(label_list)}
    labels = np.array([label_to_idx[l] for l in admin1_labels])

    n_classes = len(label_list)
    print(f"  Final classes: {n_classes}")

    # Store admin1 -> median coord (for later use)
    admin1_medians = {}
    for label in label_list:
        mask = admin1_labels == label
        if mask.sum() > 0:
            admin1_medians[label] = (
                float(np.median(lats[mask])),
                float(np.median(lons[mask]))
            )

    # Split
    train_idx, val_idx = train_test_split(
        np.arange(len(features)), test_size=0.15,
        random_state=42, stratify=labels
    )

    train_ds = FeatureDataset(features[train_idx], labels[train_idx])
    val_ds = FeatureDataset(features[val_idx], labels[val_idx])

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)

    print(f"\nTrain: {len(train_ds)}, Val: {len(val_ds)}")

    model = Admin1Classifier(768, n_classes, DROPOUT).to(device)
    print(f"Params: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=LR, epochs=EPOCHS,
        steps_per_epoch=len(train_loader), pct_start=0.1
    )

    print("\n" + "="*50)
    print("TRAINING ADMIN1 CLASSIFIER")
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
        val_correct = 0
        val_seen = 0
        top5_correct = 0
        with torch.no_grad():
            for feats, labs in val_loader:
                feats = feats.to(device); labs = labs.to(device)
                logits = model(feats)
                val_correct += (logits.argmax(1) == labs).sum().item()
                top5 = logits.topk(5, dim=-1).indices
                top5_correct += (top5 == labs.unsqueeze(1)).any(dim=1).sum().item()
                val_seen += feats.size(0)

        val_acc = val_correct / val_seen * 100
        top5_acc = top5_correct / val_seen * 100
        print(f"E{epoch:2d} | loss {train_loss:.4f} | tr {train_acc:.2f}% | val {val_acc:.2f}% | top5 {top5_acc:.2f}%")

        if val_acc > best_acc:
            best_acc = val_acc
            best_state = {
                'model_state_dict': model.state_dict(),
                'label_list': label_list,
                'admin1_medians': admin1_medians,
                'n_classes': n_classes,
                'dropout': DROPOUT,
                'best_val_acc': best_acc,
                'top5_acc': top5_acc,
                'epoch': epoch,
            }

    torch.save(best_state, SAVE_PATH)
    print(f"\nDone. Best val acc: {best_acc:.2f}%")
    print(f"Top-5 acc: {best_state['top5_acc']:.2f}%")
    print(f"Saved: {SAVE_PATH}")


if __name__ == '__main__':
    main()