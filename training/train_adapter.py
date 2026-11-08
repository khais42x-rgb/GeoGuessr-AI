"""
train_adapter.py - Train a rules-compliant adapter on GeoCLIP features

STRATEGY:
    Load precomputed features → train a small MLP head that:
    1. Predicts geographic cell (classification)
    2. Predicts refined 3D coordinates (regression)
    3. Predicts confidence radius

This is "task-specific training on top of a pretrained backbone",
which satisfies Rule 4.2 of the hackathon.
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


# ============ CONFIG ============
FEATURES_FILE = 'models/geoclip_train_features.npz'
SAVE_PATH     = 'models/geoclip_adapter.pth'

N_CELLS       = 75
EPOCHS        = 50           # fast because features are precomputed
BATCH_SIZE    = 256
LR            = 1e-3
WEIGHT_DECAY  = 5e-4
DROPOUT       = 0.3
# =================================


# ---------- Utilities ----------
EARTH_RADIUS_KM = 6371.0

def latlon_to_xyz_np(lat, lon):
    lat_r = np.radians(np.asarray(lat, dtype=np.float64))
    lon_r = np.radians(np.asarray(lon, dtype=np.float64))
    x = np.cos(lat_r) * np.cos(lon_r)
    y = np.cos(lat_r) * np.sin(lon_r)
    z = np.sin(lat_r)
    return np.stack([x, y, z], axis=-1)

def xyz_to_latlon_np(xyz):
    xyz = np.asarray(xyz, dtype=np.float64)
    norm = np.linalg.norm(xyz, axis=-1, keepdims=True)
    xyz = xyz / np.clip(norm, 1e-8, None)
    x, y, z = xyz[..., 0], xyz[..., 1], xyz[..., 2]
    lat = np.degrees(np.arcsin(np.clip(z, -1, 1)))
    lon = np.degrees(np.arctan2(y, x))
    return lat, lon

def haversine_np(lat1, lon1, lat2, lon2):
    lat1 = np.radians(np.asarray(lat1, dtype=np.float64))
    lon1 = np.radians(np.asarray(lon1, dtype=np.float64))
    lat2 = np.radians(np.asarray(lat2, dtype=np.float64))
    lon2 = np.radians(np.asarray(lon2, dtype=np.float64))
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2)**2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


# ---------- Feature Dataset ----------
class FeatureDataset(Dataset):
    def __init__(self, features, xyz, cells, latlon):
        self.features = torch.from_numpy(features).float()
        self.xyz      = torch.from_numpy(xyz).float()
        self.cells    = torch.from_numpy(cells).long()
        self.latlon   = torch.from_numpy(latlon).float()

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return (self.features[idx], self.xyz[idx],
                self.cells[idx], self.latlon[idx])


# ---------- Adapter Model ----------
class GeoCLIPAdapter(nn.Module):
    """
    Adapter head on top of GeoCLIP features.
    Trained on our task-specific noisy dataset.
    """
    def __init__(self, feat_dim=768, n_cells=75, dropout=0.3):
        super().__init__()
        self.n_cells = n_cells

        # Trunk
        self.trunk = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Dropout(dropout),
            nn.Linear(feat_dim, 512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
        )

        # 3 heads
        self.cell_head = nn.Linear(256, n_cells)
        self.xyz_head  = nn.Sequential(
            nn.Linear(256, 64), nn.GELU(), nn.Linear(64, 3)
        )
        self.conf_head = nn.Sequential(
            nn.Linear(256, 32), nn.GELU(), nn.Linear(32, 1)
        )

    def forward(self, feats):
        h = self.trunk(feats)
        cell_logits = self.cell_head(h)
        xyz = F.normalize(self.xyz_head(h), dim=-1, eps=1e-8)
        log_r = self.conf_head(h).squeeze(-1)
        return cell_logits, xyz, log_r


def main():
    os.makedirs('models', exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # ---- Load features ----
    print(f"\nLoading features from {FEATURES_FILE}...")
    data = np.load(FEATURES_FILE)
    features  = data['features']         # (N, 768)
    lats      = data['lats']              # (N,)
    lons      = data['lons']              # (N,)
    image_ids = data['image_ids']

    print(f"  Features: {features.shape}")
    print(f"  Coord range: lat [{lats.min():.1f}, {lats.max():.1f}], "
          f"lon [{lons.min():.1f}, {lons.max():.1f}]")

    # ---- Build cells ----
    print(f"\nBuilding {N_CELLS} geo-cells via k-means...")
    xyz_all = latlon_to_xyz_np(lats, lons)
    kmeans = KMeans(n_clusters=N_CELLS, n_init=10, random_state=42)
    cells = kmeans.fit_predict(xyz_all).astype(np.int64)
    cell_centers = kmeans.cluster_centers_
    cell_centers = cell_centers / np.linalg.norm(cell_centers, axis=1, keepdims=True)
    cell_lat, cell_lon = xyz_to_latlon_np(cell_centers)
    cell_latlon = np.stack([cell_lat, cell_lon], axis=1)

    counts = np.bincount(cells, minlength=N_CELLS)
    print(f"  Cells: min={counts.min()}, max={counts.max()}, "
          f"median={int(np.median(counts))}")

    # ---- Split ----
    latlon_all = np.stack([lats, lons], axis=1).astype(np.float32)
    xyz_all_f  = xyz_all.astype(np.float32)

    idx = np.arange(len(features))
    train_idx, val_idx = train_test_split(
        idx, test_size=0.15, random_state=42, stratify=cells
    )

    train_ds = FeatureDataset(features[train_idx], xyz_all_f[train_idx],
                              cells[train_idx], latlon_all[train_idx])
    val_ds   = FeatureDataset(features[val_idx],   xyz_all_f[val_idx],
                              cells[val_idx],   latlon_all[val_idx])

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=0, pin_memory=True)
    val_loader   = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=0, pin_memory=True)

    print(f"\n  Train: {len(train_ds)}   Val: {len(val_ds)}")

    # ---- Model ----
    model = GeoCLIPAdapter(feat_dim=768, n_cells=N_CELLS, dropout=DROPOUT).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nAdapter params: {n_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR,
                                  weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=LR, epochs=EPOCHS,
        steps_per_epoch=len(train_loader), pct_start=0.1
    )

    cell_xyz_t = torch.from_numpy(cell_centers.astype(np.float32)).to(device)

    # ---- Training loop ----
    print("\n" + "=" * 50)
    print("TRAINING ADAPTER")
    print("=" * 50)

    best_median = float('inf')
    best_state = None

    for epoch in range(1, EPOCHS + 1):
        # --- Train ---
        model.train()
        total_loss = 0.0
        n_batches = 0
        correct = 0
        seen = 0

        for feats, xyz, cell, _latlon in train_loader:
            feats = feats.to(device, non_blocking=True)
            xyz   = xyz.to(device, non_blocking=True)
            cell  = cell.to(device, non_blocking=True)

            cell_logits, pred_xyz, log_r = model(feats)

            # Cell loss
            cell_loss = F.cross_entropy(cell_logits, cell, label_smoothing=0.1)

            # XYZ loss (cosine)
            cos_sim = torch.sum(pred_xyz * xyz, dim=-1)
            xyz_loss = torch.mean(1.0 - cos_sim)

            # Conf loss (predict actual error)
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
            n_batches += 1
            correct += (cell_logits.argmax(1) == cell).sum().item()
            seen += feats.size(0)

        train_loss = total_loss / n_batches
        train_acc = correct / seen * 100

        # --- Validate ---
        model.eval()
        val_correct = 0
        val_seen = 0
        all_pred_lat, all_pred_lon = [], []
        all_true_lat, all_true_lon = [], []

        with torch.no_grad():
            for feats, xyz, cell, latlon in val_loader:
                feats = feats.to(device, non_blocking=True)
                cell  = cell.to(device, non_blocking=True)

                cell_logits, pred_xyz, log_r = model(feats)
                val_correct += (cell_logits.argmax(1) == cell).sum().item()
                val_seen += feats.size(0)

                # Decode: top-10 cells weighted average + xyz refine
                probs = F.softmax(cell_logits, dim=-1)
                top_p, top_i = torch.topk(probs, k=10, dim=-1)
                top_p = top_p / top_p.sum(dim=-1, keepdim=True)
                centers = cell_xyz_t[top_i]                     # (B, 10, 3)
                cell_xyz = torch.sum(centers * top_p.unsqueeze(-1), dim=1)
                cell_xyz = F.normalize(cell_xyz, dim=-1)
                final_xyz = F.normalize(0.75 * cell_xyz + 0.25 * pred_xyz, dim=-1)

                lat_rad = torch.asin(torch.clamp(final_xyz[:, 2], -1, 1))
                lon_rad = torch.atan2(final_xyz[:, 1], final_xyz[:, 0])
                plat = torch.rad2deg(lat_rad).cpu().numpy()
                plon = torch.rad2deg(lon_rad).cpu().numpy()

                all_pred_lat.append(plat)
                all_pred_lon.append(plon)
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

        print(f"E{epoch:2d}/{EPOCHS} | loss {train_loss:.4f} | "
              f"tr_acc {train_acc:5.2f}% | val_acc {val_acc:5.2f}% | "
              f"MEDIAN {median_km:6.0f} km | w750 {w750:5.2f}%")

        if median_km < best_median:
            best_median = median_km
            best_state = {
                'model_state_dict': model.state_dict(),
                'cell_latlon': cell_latlon,
                'n_cells': N_CELLS,
                'dropout': DROPOUT,
                'best_median': best_median,
                'val_w750': w750,
                'epoch': epoch,
            }

    # Save best
    torch.save(best_state, SAVE_PATH)
    print(f"\n{'='*50}")
    print(f"Done! Best val median: {best_median:.1f} km")
    print(f"Saved to: {SAVE_PATH}")


if __name__ == '__main__':
    main()