"""
dataset.py - Data loading for DINOv2

Key change: image size and normalization match DINOv2's expectations.
DINOv2 uses ImageNet mean/std, same as ResNet, so we're fine.
"""

import os
import numpy as np
import pandas as pd
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from sklearn.model_selection import train_test_split

from utils import latlon_to_xyz


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


def build_transforms(is_training, img_size=224):
    """
    DINOv2 wants patches of 14x14, so img_size must be a multiple of 14.
    224 works (= 16 * 14). Also 252 (= 18 * 14) if you want higher res.
    """
    if is_training:
        return transforms.Compose([
            transforms.RandomResizedCrop(
                img_size,
                scale=(0.6, 1.0),
                ratio=(0.8, 1.25),
            ),
            transforms.ColorJitter(
                brightness=0.3, contrast=0.3,
                saturation=0.3, hue=0.05,
            ),
            transforms.RandomGrayscale(p=0.05),
            transforms.RandomApply(
                [transforms.GaussianBlur(3, sigma=(0.1, 1.5))],
                p=0.15
            ),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            transforms.RandomErasing(
                p=0.25, scale=(0.02, 0.15), value='random',
            ),
        ])

    return transforms.Compose([
        transforms.Resize(int(img_size * 1.14)),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class GeoDataset(Dataset):

    def __init__(self, dataframe, image_dir, cell_centers_xyz,
                 is_training=True, img_size=224):
        self.df        = dataframe.reset_index(drop=True)
        self.image_dir = image_dir
        self.transform = build_transforms(is_training, img_size)

        lat = self.df['latitude'].values
        lon = self.df['longitude'].values

        self.xyz    = latlon_to_xyz(lat, lon).astype(np.float32)
        self.latlon = np.stack([lat, lon], axis=1).astype(np.float32)

        similarity  = self.xyz @ cell_centers_xyz.T
        self.cells  = np.argmax(similarity, axis=1).astype(np.int64)
        self.image_ids = self.df['image_id'].values

        split = "train" if is_training else "val"
        print(f"  {split}: {len(self.df)} images, "
              f"{len(np.unique(self.cells))} cells")

    def get_cell_weights(self):
        counts = np.bincount(self.cells,
                             minlength=int(self.cells.max()) + 1)
        cell_w = 1.0 / np.sqrt(counts + 1)
        return cell_w[self.cells]

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img_path = os.path.join(
            self.image_dir,
            f"{self.image_ids[idx]}.jpg"
        )

        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"  Could not load {img_path}: {e}")
            image = Image.new('RGB', (224, 224), (0, 0, 0))

        image = self.transform(image)

        return (
            image,
            torch.from_numpy(self.xyz[idx]),
            int(self.cells[idx]),
            torch.from_numpy(self.latlon[idx]),
        )


class GeoTestDataset(Dataset):

    def __init__(self, image_dir, img_size=224):
        self.image_dir = image_dir
        self.filenames = sorted([
            f for f in os.listdir(image_dir)
            if f.lower().endswith(('.jpg', '.jpeg', '.png'))
        ])
        self.transform = build_transforms(False, img_size)
        print(f"Found {len(self.filenames)} test images")

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        fname = self.filenames[idx]
        path  = os.path.join(self.image_dir, fname)

        try:
            image = Image.open(path).convert('RGB')
        except Exception:
            image = Image.new('RGB', (224, 224), (0, 0, 0))

        # KEEP .jpg — Kaggle wants full filename as image_id
        return self.transform(image), fname


def create_data_loaders(csv_path, image_dir, cell_centers_xyz,
                        batch_size=48, num_workers=4,
                        img_size=224, val_frac=0.15,
                        use_weighted_sampler=True):
    print("\nLoading dataset...")
    df = pd.read_csv(csv_path)
    print(f"  Total: {len(df)} images")

    try:
        temp_xyz = latlon_to_xyz(
            df['latitude'].values, df['longitude'].values
        )
        temp_cells = np.argmax(temp_xyz @ cell_centers_xyz.T, axis=1)

        train_df, val_df = train_test_split(
            df, test_size=val_frac, random_state=42,
            shuffle=True, stratify=temp_cells,
        )
        print("  Split: stratified by cell")
    except ValueError:
        train_df, val_df = train_test_split(
            df, test_size=val_frac, random_state=42, shuffle=True
        )
        print("  Split: random")

    train_ds = GeoDataset(train_df, image_dir, cell_centers_xyz,
                          is_training=True, img_size=img_size)
    val_ds   = GeoDataset(val_df, image_dir, cell_centers_xyz,
                          is_training=False, img_size=img_size)

    common = dict(
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
    )

    if use_weighted_sampler:
        weights = train_ds.get_cell_weights()
        sampler = WeightedRandomSampler(
            weights=weights.tolist(),
            num_samples=len(weights),
            replacement=True,
        )
        train_loader = DataLoader(
            train_ds, batch_size=batch_size,
            sampler=sampler, drop_last=True, **common
        )
        print("  Sampler: weighted")
    else:
        train_loader = DataLoader(
            train_ds, batch_size=batch_size,
            shuffle=True, drop_last=True, **common
        )

    val_loader = DataLoader(
        val_ds, batch_size=batch_size * 2,
        shuffle=False, drop_last=False, **common
    )

    print(f"  Train batches: {len(train_loader)}")
    print(f"  Val batches:   {len(val_loader)}")

    return train_loader, val_loader