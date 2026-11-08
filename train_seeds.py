"""
Train 3 adapters with different seeds on the 269k combined dataset.
Runs unattended. Saves each as adapter_seed_X.pth.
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


INT_FEATURES = 'models/geoclip_train_features.npz'
EXT_FEATURES = 'models/openclip_external_features.npz'

N_CELLS = 75
EPOCHS = 30
BATCH_SIZE = 512
LR = 8e-4
WEIGHT_DECAY = 5e-4
DROPOUT = 0.4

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


def train_one_adapter(seed, features, lats, lons, xyz_all, cells, latlon_all,
                      cell_centers, cell_xyz_t, sources, device, save_path):
    """Train one adapter with given seed."""
    print(f"\n{'='*50}")
    print(f"TRAINING SEED {seed}")
    print(f"{'='*50}")

    torch.manual_seed(seed)
    np.random.seed(seed)

    int_indices = np.where(sources == 0)[0]
    ext_indices = np.where(sources == 1)[0]

    int_train_idx, val_idx = train_test_split(
        int_indices, test_size=0.15, random_state=seed
    )
    train_idx = np.concatenate([int_train_idx, ext_indices])
    np.random.shuffle(train_idx)

    train_ds = FeatureDataset(features[train_idx], xyz_all[train_idx],
                              cells[train_idx], latlon_all[train_idx])
    val_ds = FeatureDataset(features[val_idx], xyz_all[val_idx],
                            cells[val_idx], latlon_all[val_idx])
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=0, pin_memory=True)

    model = AdapterV2(768, N_CELLS, DROPOUT).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=LR, epochs=EPOCHS,
        steps_per_epoch=len(train_loader), pct_start=0.1
    )

    best_median = float('inf')
    best_state = None
    bad_epochs = 0
    patience = 5

    for epoch in range(1, EPOCHS + 1):
        model.train()
        for feats, xyz, cell, _ in train_loader:
            feats = feats.to(device, non_blocking=True)
            xyz = xyz.to(device, non_blocking=True)
            cell = cell.to(device, non_blocking=True)

            use_mixup = np.random.rand() < 0.5
            if use_mixup:
                m_feats, m_cells, m_xyz = mixup_features(feats, cell, xyz, N_CELLS)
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

        # Quick val
        model.eval()
        all_pred_lat, all_pred_lon = [], []
        all_true_lat, all_true_lon = [], []
        with torch.no_grad():
            for feats, xyz, cell, latlon in val_loader:
                feats = feats.to(device); cell = cell.to(device)
                cell_logits, pred_xyz, log_r = model(feats)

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

        print(f"  Seed {seed} E{epoch:2d} | MEDIAN {median_km:6.0f} km")

        if median_km < best_median:
            best_median = median_km
            bad_epochs = 0
            best_state = {
                'model_state_dict': model.state_dict(),
                'cell_latlon': np.stack([xyz_to_latlon_np(cell_centers)[0],
                                          xyz_to_latlon_np(cell_centers)[1]], axis=1),
                'n_cells': N_CELLS,
                'dropout': DROPOUT,
                'best_median': best_median,
                'seed': seed,
            }
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"  Early stopping seed {seed}")
                break

    torch.save(best_state, save_path)
    print(f"  Saved seed {seed} to {save_path} - best {best_median:.0f} km")
    return best_median


def main():
    device = torch.device('cuda')
    print(f"Device: {device}")

    # Load features
    int_data = np.load(INT_FEATURES, allow_pickle=True)
    ext_data = np.load(EXT_FEATURES, allow_pickle=True)

    features = np.concatenate([int_data['features'], ext_data['features']]).astype(np.float32)
    lats = np.concatenate([int_data['lats'], ext_data['lats']]).astype(np.float32)
    lons = np.concatenate([int_data['lons'], ext_data['lons']]).astype(np.float32)
    sources = np.concatenate([
        np.zeros(len(int_data['features']), dtype=np.int64),
        np.ones(len(ext_data['features']), dtype=np.int64)
    ])

    print(f"Combined: {features.shape}")

    xyz_all = latlon_to_xyz_np(lats, lons).astype(np.float32)
    kmeans = KMeans(n_clusters=N_CELLS, n_init=10, random_state=42)
    kmeans.fit(xyz_all)
    cell_centers = kmeans.cluster_centers_
    cell_centers = cell_centers / np.linalg.norm(cell_centers, axis=1, keepdims=True)

    similarity = xyz_all @ cell_centers.T
    cells = np.argmax(similarity, axis=1).astype(np.int64)
    latlon_all = np.stack([lats, lons], axis=1).astype(np.float32)
    cell_xyz_t = torch.from_numpy(cell_centers.astype(np.float32)).to(device)

    # Train seeds
    os.makedirs('models', exist_ok=True)
    results = []
    for seed in [123, 456, 789]:
        save_path = f'models/adapter_seed_{seed}.pth'
        best = train_one_adapter(seed, features, lats, lons, xyz_all,
                                  cells, latlon_all, cell_centers, cell_xyz_t,
                                  sources, device, save_path)
        results.append((seed, best))

    print("\n" + "="*50)
    print("ALL SEEDS DONE")
    print("="*50)
    for seed, best in results:
        print(f"  Seed {seed}: {best:.0f} km")


if __name__ == '__main__':
    main()