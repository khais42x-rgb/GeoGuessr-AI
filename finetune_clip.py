"""
finetune_clip.py - Fine-tune OpenAI CLIP ViT-L/14 for geolocation.
Unfreeze last 4 transformer blocks. Train with our classification head.
Uses features from actual images (not precomputed).
Two stages: Stage 1 = head only (5 epochs), Stage 2 = unfreeze last blocks (15 epochs).
"""

import os
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.amp import autocast, GradScaler
from torchvision import transforms
from PIL import Image
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
import open_clip


CSV_PATH   = 'noised_dataset/ground_truth_coordinates.csv'
IMG_DIR    = 'noised_dataset/images'
SAVE_PATH  = 'models/clip_finetuned.pth'
IMG_SIZE   = 224
BATCH_SIZE = 24    # small — CLIP-L is big
N_CELLS    = 75
DROPOUT    = 0.4
NUM_WORKERS = 0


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


class GeoImageDataset(Dataset):
    def __init__(self, df, img_dir, xyz, cells, latlon, transform, is_train=True):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.xyz = xyz
        self.cells = cells
        self.latlon = latlon
        self.transform = transform
        self.is_train = is_train
        self.image_ids = df['image_id'].values

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img_path = os.path.join(self.img_dir, f"{self.image_ids[idx]}.jpg")
        try:
            image = Image.open(img_path).convert('RGB')
            image = self.transform(image)
        except Exception:
            image = torch.zeros(3, IMG_SIZE, IMG_SIZE)
        return (image,
                torch.from_numpy(self.xyz[idx]).float(),
                int(self.cells[idx]),
                torch.from_numpy(self.latlon[idx]).float())


class CLIPGeoModel(nn.Module):
    def __init__(self, clip_model, feat_dim=768, n_cells=75, dropout=0.4):
        super().__init__()
        self.clip = clip_model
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

    def freeze_backbone(self):
        for p in self.clip.parameters():
            p.requires_grad = False

    def unfreeze_last_blocks(self, n_blocks=4):
        # For OpenCLIP ViT-L, visual transformer has 24 blocks
        blocks = self.clip.visual.transformer.resblocks
        for i, block in enumerate(blocks):
            if i >= len(blocks) - n_blocks:
                for p in block.parameters():
                    p.requires_grad = True
        # Also unfreeze final norm
        for p in self.clip.visual.ln_post.parameters():
            p.requires_grad = True

    def encode(self, image):
        return self.clip.encode_image(image)

    def forward(self, image):
        feats = self.encode(image).float()
        h = self.trunk(feats)
        return (
            self.cell_head(h),
            F.normalize(self.xyz_head(h), dim=-1, eps=1e-8),
            self.conf_head(h).squeeze(-1),
        )


def run_epoch(model, loader, optimizer, scheduler, scaler, device, cell_xyz_t,
              is_train=True, mixup_prob=0.5):
    if is_train:
        model.train()
    else:
        model.eval()

    total_loss = 0
    n_batches = 0
    correct = 0
    seen = 0

    all_pred_lat, all_pred_lon = [], []
    all_true_lat, all_true_lon = [], []

    with torch.set_grad_enabled(is_train):
        for images, xyz, cell, latlon in loader:
            images = images.to(device, non_blocking=True)
            xyz = xyz.to(device, non_blocking=True)
            cell = cell.to(device, non_blocking=True)

            if is_train and np.random.rand() < mixup_prob:
                lam = max(np.random.beta(0.3, 0.3), 1 - np.random.beta(0.3, 0.3))
                perm = torch.randperm(images.size(0), device=device)
                images = lam * images + (1 - lam) * images[perm]
                cell_oh = F.one_hot(cell, model.n_cells).float()
                mixed_cells = lam * cell_oh + (1 - lam) * cell_oh[perm]
                mixed_xyz = F.normalize(lam * xyz + (1 - lam) * xyz[perm], dim=-1)
                use_mixup = True
            else:
                mixed_cells = cell
                mixed_xyz = xyz
                use_mixup = False

            with autocast('cuda', enabled=is_train):
                cell_logits, pred_xyz, log_r = model(images)

                if use_mixup:
                    log_probs = F.log_softmax(cell_logits, dim=-1)
                    cell_loss = -(mixed_cells * log_probs).sum(dim=-1).mean()
                else:
                    cell_loss = F.cross_entropy(cell_logits, mixed_cells, label_smoothing=0.1)

                cos_sim = torch.sum(pred_xyz * mixed_xyz, dim=-1)
                xyz_loss = torch.mean(1.0 - cos_sim)

                with torch.no_grad():
                    cos_e = torch.clamp(torch.sum(pred_xyz * xyz, dim=-1), -1+1e-7, 1-1e-7)
                    err_km = EARTH_RADIUS_KM * torch.acos(cos_e)
                    target = torch.log1p(err_km)
                conf_loss = F.smooth_l1_loss(log_r, target)

                loss = cell_loss + 0.5 * xyz_loss + 0.2 * conf_loss

            if is_train:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()

            total_loss += loss.item()
            n_batches += 1

            if not use_mixup or not is_train:
                correct += (cell_logits.argmax(1) == cell).sum().item()
                seen += images.size(0)

            if not is_train:
                probs = F.softmax(cell_logits.float(), dim=-1)
                top_p, top_i = torch.topk(probs, k=10, dim=-1)
                top_p = top_p / top_p.sum(dim=-1, keepdim=True)
                centers = cell_xyz_t[top_i]
                cell_xyz = F.normalize(torch.sum(centers * top_p.unsqueeze(-1), dim=1), dim=-1)
                final_xyz = F.normalize(0.75 * cell_xyz + 0.25 * pred_xyz.float(), dim=-1)
                lat_rad = torch.asin(torch.clamp(final_xyz[:, 2], -1, 1))
                lon_rad = torch.atan2(final_xyz[:, 1], final_xyz[:, 0])
                all_pred_lat.append(torch.rad2deg(lat_rad).cpu().numpy())
                all_pred_lon.append(torch.rad2deg(lon_rad).cpu().numpy())
                all_true_lat.append(latlon[:, 0].numpy())
                all_true_lon.append(latlon[:, 1].numpy())

    stats = {
        'loss': total_loss / n_batches,
        'acc': correct / max(seen, 1) * 100,
    }
    if not is_train and len(all_pred_lat) > 0:
        pred_lat = np.concatenate(all_pred_lat)
        pred_lon = np.concatenate(all_pred_lon)
        true_lat = np.concatenate(all_true_lat)
        true_lon = np.concatenate(all_true_lon)
        errors = haversine_np(pred_lat, pred_lon, true_lat, true_lon)
        stats['median_km'] = float(np.median(errors))
        stats['w750'] = float(np.mean(errors < 750) * 100)

    return stats


def main():
    os.makedirs('models', exist_ok=True)
    device = torch.device('cuda')
    print(f"Device: {device}")

    # ---- Load CLIP ----
    print("\nLoading OpenAI CLIP ViT-L/14...")
    clip_model, _, preprocess = open_clip.create_model_and_transforms(
        'ViT-L-14', pretrained='openai'
    )

    model = CLIPGeoModel(clip_model, feat_dim=768, n_cells=N_CELLS, dropout=DROPOUT).to(device)
    print(f"Model built. Total params: {sum(p.numel() for p in model.parameters()):,}")

    # ---- Data ----
    print("\nLoading dataset...")
    df = pd.read_csv(CSV_PATH)
    existing = df['image_id'].apply(
        lambda x: os.path.exists(os.path.join(IMG_DIR, f"{x}.jpg"))
    )
    df = df[existing].reset_index(drop=True)
    print(f"  Images: {len(df)}")

    # Build cells
    xyz_all = latlon_to_xyz_np(df['latitude'].values, df['longitude'].values)
    kmeans = KMeans(n_clusters=N_CELLS, n_init=10, random_state=42)
    kmeans.fit(xyz_all)
    cell_centers = kmeans.cluster_centers_
    cell_centers = cell_centers / np.linalg.norm(cell_centers, axis=1, keepdims=True)
    cell_lat, cell_lon = xyz_to_latlon_np(cell_centers)
    cell_latlon = np.stack([cell_lat, cell_lon], axis=1)
    cell_xyz_t = torch.from_numpy(cell_centers.astype(np.float32)).to(device)

    similarity = xyz_all @ cell_centers.T
    cells = np.argmax(similarity, axis=1).astype(np.int64)
    latlon_all = df[['latitude', 'longitude']].values.astype(np.float32)

    train_idx, val_idx = train_test_split(
        np.arange(len(df)), test_size=0.15, random_state=42, stratify=cells
    )

    # Augmentation
    IMAGENET_MEAN = [0.48145466, 0.4578275, 0.40821073]  # CLIP's specific normalization
    IMAGENET_STD  = [0.26862954, 0.26130258, 0.27577711]

    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.65, 1.0)),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05),
        transforms.RandomApply([transforms.GaussianBlur(3, sigma=(0.1, 1.5))], p=0.15),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.15)),
    ])

    val_transform = transforms.Compose([
        transforms.Resize(int(IMG_SIZE * 1.14)),
        transforms.CenterCrop(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    train_ds = GeoImageDataset(df.iloc[train_idx], IMG_DIR,
                                xyz_all.astype(np.float32)[train_idx],
                                cells[train_idx], latlon_all[train_idx],
                                train_transform, is_train=True)
    val_ds = GeoImageDataset(df.iloc[val_idx], IMG_DIR,
                              xyz_all.astype(np.float32)[val_idx],
                              cells[val_idx], latlon_all[val_idx],
                              val_transform, is_train=False)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=NUM_WORKERS, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE * 2, shuffle=False,
                            num_workers=NUM_WORKERS, pin_memory=True)

    print(f"  Train: {len(train_ds)}   Val: {len(val_ds)}")

    # ==========================================
    # STAGE 1: Head only (5 epochs)
    # ==========================================
    print("\n" + "="*50)
    print("STAGE 1: Head Only (5 epochs)")
    print("="*50)

    model.freeze_backbone()
    head_params = [p for n, p in model.named_parameters() if 'clip' not in n and p.requires_grad]
    optimizer = torch.optim.AdamW(head_params, lr=1e-3, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=1e-3, epochs=5, steps_per_epoch=len(train_loader), pct_start=0.1
    )
    scaler = GradScaler('cuda')

    best_median = float('inf')
    best_state = None

    for epoch in range(1, 6):
        t0 = time.time()
        train_stats = run_epoch(model, train_loader, optimizer, scheduler, scaler,
                                device, cell_xyz_t, is_train=True)
        val_stats = run_epoch(model, val_loader, None, None, None,
                              device, cell_xyz_t, is_train=False)
        print(f"S1 E{epoch}/5 | tr_loss {train_stats['loss']:.4f} | "
              f"val_loss {val_stats['loss']:.4f} | val_acc {val_stats['acc']:.2f}% | "
              f"MEDIAN {val_stats['median_km']:.0f} km | {time.time()-t0:.0f}s")
        if val_stats['median_km'] < best_median:
            best_median = val_stats['median_km']
            best_state = {
                'model_state_dict': model.state_dict(),
                'cell_latlon': cell_latlon,
                'n_cells': N_CELLS,
                'best_median': best_median,
                'stage': 1,
                'epoch': epoch,
            }

    # ==========================================
    # STAGE 2: Unfreeze last 4 blocks (15 epochs)
    # ==========================================
    print("\n" + "="*50)
    print("STAGE 2: Fine-tune last 4 blocks (15 epochs)")
    print("="*50)

    model.load_state_dict(best_state['model_state_dict'])
    model.unfreeze_last_blocks(n_blocks=4)

    # Different LR for backbone vs head
    backbone_params = [p for n, p in model.named_parameters() if 'clip' in n and p.requires_grad]
    head_params = [p for n, p in model.named_parameters() if 'clip' not in n and p.requires_grad]

    optimizer = torch.optim.AdamW([
        {'params': backbone_params, 'lr': 2e-5},
        {'params': head_params, 'lr': 3e-4},
    ], weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=[2e-5, 3e-4], epochs=15,
        steps_per_epoch=len(train_loader), pct_start=0.1
    )
    scaler = GradScaler('cuda')

    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable params: {n_trainable:,}")

    for epoch in range(1, 16):
        t0 = time.time()
        train_stats = run_epoch(model, train_loader, optimizer, scheduler, scaler,
                                device, cell_xyz_t, is_train=True)
        val_stats = run_epoch(model, val_loader, None, None, None,
                              device, cell_xyz_t, is_train=False)
        print(f"S2 E{epoch}/15 | tr_loss {train_stats['loss']:.4f} | "
              f"val_loss {val_stats['loss']:.4f} | val_acc {val_stats['acc']:.2f}% | "
              f"MEDIAN {val_stats['median_km']:.0f} km | w750 {val_stats['w750']:.1f}% | "
              f"{time.time()-t0:.0f}s")
        if val_stats['median_km'] < best_median:
            best_median = val_stats['median_km']
            best_state = {
                'model_state_dict': model.state_dict(),
                'cell_latlon': cell_latlon,
                'n_cells': N_CELLS,
                'best_median': best_median,
                'stage': 2,
                'epoch': epoch,
            }
            print(f"  → NEW BEST: {best_median:.0f} km")

    torch.save(best_state, SAVE_PATH)
    print(f"\n{'='*50}")
    print(f"Done! Best val median: {best_median:.1f} km")
    print(f"Saved to: {SAVE_PATH}")


if __name__ == '__main__':
    main()