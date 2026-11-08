"""
train_adapter_combined.py - Train adapter on combined dataset:
  - 19k original noisy features (from GeoCLIP CLIP encoder)
  - 30k external OSV5M features (from same encoder)

Same adapter architecture as v2, but with 2.6x more data.
Also uses source flag to slightly weight external data (cleaner).
"""

import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split


# Features from adapter v2 pipeline
INTERNAL_FEATURES = 'models/geoclip_train_features.npz'
EXTERNAL_FEATURES = 'models/openclip_external_features.npz'
SAVE_PATH = 'models/adapter_combined.pth'

N_CELLS = 75
EPOCHS = 40
BATCH_SIZE = 512
LR = 8e-4
WEIGHT_DECAY = 5e-4
DROPOUT = 0.4
MIXUP_ALPHA = 0.3
MIXUP_PROB = 0.5

EARTH_RADIUS_KM = 6371.0


def latlon_to_xyz_np(lat, lon):
    lat_r = np.radians(np.asarray(lat, dtype=np.float64))
    lon_r = np.radians(np.asarray(lon, dtype=np.float64))
    return np.stack([
        np.cos(lat_r) * np.cos(lon_r),
        np.cos(lat_r) * np.sin(lon_r),
        np.sin(lat_r)
    ], axis=-1)


def xyz_to_latlon_np(xyz):
    xyz = xyz / np.clip(np.linalg.norm(xyz, axis=-1, keepdims=True), 1e-8, None)
    return (
        np.degrees(np.arcsin(np.clip(xyz[..., 2], -1, 1))),
        np.degrees(np.arctan2(xyz[..., 1], xyz[..., 0]))
    )


def haversine_np(lat1, lon1, lat2, lon2):
    lat1 = np.radians(np.asarray(lat1)); lon1 = np.radians(np.asarray(lon1))
    lat2 = np.radians(np.asarray(lat2)); lon2 = np.radians(np.asarray(lon2))
    dlat = lat2 - lat1; dlon = lon2 - lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2)**2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


class FeatureDataset(Dataset):
    def __init__(self, features, xyz, cells, latlon):
        self.features = torch.from_numpy(features).float()
        self.xyz = torch.from_numpy(xyz).float()
        self.cells = torch.from_numpy(cells).long()
        self.latlon = torch.from_numpy(latlon).float()
    def __len__(self):
        return len(self.features)
    def __getitem__(self, idx):
        return self.features[idx], self.xyz[idx], self.cells[idx], self.latlon[idx]


class AdapterV2(nn.Module):
    """Same architecture as adapter v2."""
    def __init__(self, feat_dim=768, n_cells=75, dropout=0.4):
        super().__init__()
        self.n_cells = n_cells
        self.trunk = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Dropout(dropout),
            nn.Linear(feat_dim, 384),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(384, 192),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
        )
        self.cell_head = nn.Linear(192, n_cells)
        self.xyz_head = nn.Sequential(nn.Linear(192, 48), nn.GELU(), nn.Linear(48, 3))
        self.conf_head = nn.Sequential(nn.Linear(192, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, feats):
        h = self.trunk(feats)
        return (
            self.cell_head(h),
            F.normalize(self.xyz_head(h), dim=-1, eps=1e-8),
            self.conf_head(h).squeeze(-1)
        )


def mixup_features(feats, cells, xyz, n_cells, alpha=0.3):
    lam = max(np.random.beta(alpha, alpha), 1 - np.random.beta(alpha, alpha))
    perm = torch.randperm(feats.size(0), device=feats.device)
    m_feats = lam * feats + (1 - lam) * feats[perm]
    cell_oh = F.one_hot(cells, n_cells).float()
    m_cells = lam * cell_oh + (1 - lam) * cell_oh[perm]
    m_xyz = F.normalize(lam * xyz + (1 - lam) * xyz[perm], dim=-1, eps=1e-8)
    return m_feats, m_cells, m_xyz


def main():
    os.makedirs('models', exist_ok=True)
    device = torch.device('cuda')
    print(f"Device: {device}")

    # ---- Load both feature sets ----
    print(f"\nLoading internal features...")
    int_data = np.load(INTERNAL_FEATURES, allow_pickle=True)
    int_features = int_data['features']
    int_lats = int_data['lats']
    int_lons = int_data['lons']
    print(f"  Internal: {int_features.shape}")

    print(f"\nLoading external features...")
    ext_data = np.load(EXTERNAL_FEATURES, allow_pickle=True)
    ext_features = ext_data['features']
    ext_lats = ext_data['lats']
    ext_lons = ext_data['lons']
    print(f"  External: {ext_features.shape}")

    # ---- Combine ----
    features = np.concatenate([int_features, ext_features]).astype(np.float32)
    lats = np.concatenate([int_lats, ext_lats]).astype(np.float32)
    lons = np.concatenate([int_lons, ext_lons]).astype(np.float32)
    # Source: 0 = internal, 1 = external
    sources = np.concatenate([
        np.zeros(len(int_features), dtype=np.int64),
        np.ones(len(ext_features), dtype=np.int64)
    ])
    print(f"\nCombined: {features.shape}")
    print(f"  Internal: {(sources==0).sum()}")
    print(f"  External: {(sources==1).sum()}")

    # ---- Build cells ----
    print(f"\nBuilding {N_CELLS} cells...")
    xyz_all = latlon_to_xyz_np(lats, lons)
    kmeans = KMeans(n_clusters=N_CELLS, n_init=10, random_state=42)
    kmeans.fit(xyz_all)
    cell_centers = kmeans.cluster_centers_
    cell_centers = cell_centers / np.linalg.norm(cell_centers, axis=1, keepdims=True)
    cell_lat, cell_lon = xyz_to_latlon_np(cell_centers)
    cell_latlon = np.stack([cell_lat, cell_lon], axis=1)

    similarity = xyz_all @ cell_centers.T
    cells = np.argmax(similarity, axis=1).astype(np.int64)
    latlon_all = np.stack([lats, lons], axis=1).astype(np.float32)

    counts = np.bincount(cells)
    print(f"  Cells: min={counts.min()}, max={counts.max()}, median={int(np.median(counts))}")

    # ---- Split (use ONLY internal data for val to match test distribution!) ----
    print("\nCreating splits...")
    # Val set: internal only (matches test distribution better)
    int_indices = np.where(sources == 0)[0]
    ext_indices = np.where(sources == 1)[0]

    # Split internal into train/val (no stratify - some cells too small)
    int_train_idx, val_idx = train_test_split(
        int_indices, test_size=0.15, random_state=42
    )

    # All external goes to train
    train_idx = np.concatenate([int_train_idx, ext_indices])
    np.random.seed(42)
    np.random.shuffle(train_idx)

    print(f"  Train: {len(train_idx)} ({(sources[train_idx]==0).sum()} int + {(sources[train_idx]==1).sum()} ext)")
    print(f"  Val:   {len(val_idx)} (internal only)")

    train_ds = FeatureDataset(features[train_idx], xyz_all.astype(np.float32)[train_idx],
                              cells[train_idx], latlon_all[train_idx])
    val_ds = FeatureDataset(features[val_idx], xyz_all.astype(np.float32)[val_idx],
                            cells[val_idx], latlon_all[val_idx])

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)

    model = AdapterV2(768, N_CELLS, DROPOUT).to(device)
    print(f"\nAdapter params: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=LR, epochs=EPOCHS,
        steps_per_epoch=len(train_loader), pct_start=0.1
    )
    cell_xyz_t = torch.from_numpy(cell_centers.astype(np.float32)).to(device)

    print("\n" + "="*50)
    print("TRAINING ADAPTER ON COMBINED DATA")
    print("="*50)

    best_median = float('inf')
    best_state = None
    patience = 6
    bad_epochs = 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0
        correct = 0
        seen = 0

        for feats, xyz, cell, _latlon in train_loader:
            feats = feats.to(device, non_blocking=True)
            xyz = xyz.to(device, non_blocking=True)
            cell = cell.to(device, non_blocking=True)

            use_mixup = np.random.rand() < MIXUP_PROB
            if use_mixup:
                m_feats, m_cells, m_xyz = mixup_features(feats, cell, xyz, N_CELLS, MIXUP_ALPHA)
            else:
                m_feats, m_cells, m_xyz = feats, cell, xyz

            cell_logits, pred_xyz, log_r = model(m_feats)

            if use_mixup:
                log_probs = F.log_softmax(cell_logits, dim=-1)
                cell_loss = -(m_cells * log_probs).sum(dim=-1).mean()
            else:
                cell_loss = F.cross_entropy(cell_logits, m_cells, label_smoothing=0.1)

            cos_sim = torch.sum(pred_xyz * m_xyz, dim=-1)
            xyz_loss = torch.mean(1.0 - cos_sim)

            with torch.no_grad():
                cos_e = torch.clamp(torch.sum(pred_xyz * xyz, dim=-1), -1+1e-7, 1-1e-7)
                err_km = EARTH_RADIUS_KM * torch.acos(cos_e)
                target = torch.log1p(err_km)
            conf_loss = F.smooth_l1_loss(log_r, target)

            loss = cell_loss + 0.5 * xyz_loss + 0.2 * conf_loss

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            total_loss += loss.item()
            if not use_mixup:
                correct += (cell_logits.argmax(1) == cell).sum().item()
                seen += feats.size(0)

        train_acc = correct / max(seen, 1) * 100
        train_loss = total_loss / len(train_loader)

        # Val (internal only)
        model.eval()
        val_correct = 0; val_seen = 0
        all_pred_lat, all_pred_lon = [], []
        all_true_lat, all_true_lon = [], []

        with torch.no_grad():
            for feats, xyz, cell, latlon in val_loader:
                feats = feats.to(device); cell = cell.to(device)
                cell_logits, pred_xyz, log_r = model(feats)
                val_correct += (cell_logits.argmax(1) == cell).sum().item()
                val_seen += feats.size(0)

                probs = F.softmax(cell_logits, dim=-1)
                top_p, top_i = torch.topk(probs, k=10, dim=-1)
                top_p = top_p / top_p.sum(dim=-1, keepdim=True)
                centers = cell_xyz_t[top_i]
                cell_xyz = F.normalize(torch.sum(centers * top_p.unsqueeze(-1), dim=1), dim=-1)
                final_xyz = F.normalize(0.75 * cell_xyz + 0.25 * pred_xyz, dim=-1)

                lat_rad = torch.asin(torch.clamp(final_xyz[:, 2], -1, 1))
                lon_rad = torch.atan2(final_xyz[:, 1], final_xyz[:, 0])
                all_pred_lat.append(torch.rad2deg(lat_rad).cpu().numpy())
                all_pred_lon.append(torch.rad2deg(lon_rad).cpu().numpy())
                all_true_lat.append(latlon[:, 0].numpy())
                all_true_lon.append(latlon[:, 1].numpy())

        pred_lat = np.concatenate(all_pred_lat)
        pred_lon = np.concatenate(all_pred_lon)
        true_lat = np.concatenate(all_true_lat)
        true_lon = np.concatenate(all_true_lon)
        errors = haversine_np(pred_lat, pred_lon, true_lat, true_lon)
        median_km = float(np.median(errors))
        w750 = float(np.mean(errors < 750) * 100)
        val_acc = val_correct / val_seen * 100
        gap = train_acc - val_acc

        print(f"E{epoch:2d}/{EPOCHS} | loss {train_loss:.4f} | "
              f"tr_acc {train_acc:5.2f}% | val_acc {val_acc:5.2f}% | "
              f"gap {gap:+5.1f} | MEDIAN {median_km:6.0f} km | w750 {w750:5.2f}%")

        if median_km < best_median:
            best_median = median_km
            bad_epochs = 0
            best_state = {
                'model_state_dict': model.state_dict(),
                'cell_latlon': cell_latlon,
                'n_cells': N_CELLS,
                'dropout': DROPOUT,
                'feat_dim': 768,
                'best_median': best_median,
                'epoch': epoch,
            }
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"\nEarly stopping ({patience} epochs no improvement)")
                break

    torch.save(best_state, SAVE_PATH)
    print(f"\n{'='*50}")
    print(f"Done! Best val median: {best_median:.1f} km (epoch {best_state['epoch']})")
    print(f"Saved to: {SAVE_PATH}")


if __name__ == '__main__':
    main()