"""
extract_augmented_features.py - Extract GeoCLIP features from AUGMENTED training images
Creates 5 versions of each image with different augmentations, extracts features.
This gives the adapter 5x more diverse features to learn from.
Runtime: ~25-35 min on RTX 4050.
"""

import os
import time
import torch
import numpy as np
import pandas as pd
from PIL import Image
from geoclip import GeoCLIP
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


TRAIN_CSV     = 'noised_dataset/ground_truth_coordinates.csv'
IMG_DIR       = 'noised_dataset/images'
OUTPUT_FILE   = 'models/geoclip_augmented_features.npz'
BATCH_SIZE    = 32
N_AUGMENTS    = 5           # 5 versions per image
NUM_WORKERS   = 0


# Aggressive augmentations to simulate different conditions
AUGMENTATIONS = [
    # Base (no augmentation — should reproduce our original)
    transforms.Compose([
        transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224),
    ]),

    # Aug 1: Different crop + slight color shift
    transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.7, 1.0), ratio=(0.85, 1.15)),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
    ]),

    # Aug 2: Bigger crop shift + grayscale sometimes
    transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.6, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3),
    ]),

    # Aug 3: Simulate blur (like different camera quality)
    transforms.Compose([
        transforms.Resize(240, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224),
        transforms.RandomApply([transforms.GaussianBlur(3, sigma=(0.5, 2.0))], p=0.6),
        transforms.ColorJitter(brightness=0.3, contrast=0.3),
    ]),

    # Aug 4: Random erasing (like noise/occlusion)
    transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.75, 1.0)),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    ]),
]


class AugmentedDataset(Dataset):
    def __init__(self, df, img_dir, processor, aug_idx):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.processor = processor
        self.image_ids = df['image_id'].values
        self.lats = df['latitude'].values.astype(np.float32)
        self.lons = df['longitude'].values.astype(np.float32)
        self.augment = AUGMENTATIONS[aug_idx]

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img_path = os.path.join(self.img_dir, f"{self.image_ids[idx]}.jpg")
        try:
            image = Image.open(img_path).convert('RGB')
            # Apply augmentation FIRST (as PIL)
            image = self.augment(image)
            # Then GeoCLIP's own preprocessing (normalization)
            pixel_values = self.processor(images=image, return_tensors="pt")["pixel_values"]
            pixel_values = pixel_values.squeeze(0)

            # Optional: random erasing (tensor level)
            if np.random.rand() < 0.3:
                pixel_values = transforms.RandomErasing(p=1.0, scale=(0.02, 0.15))(pixel_values)

            valid = True
        except Exception:
            pixel_values = torch.zeros(3, 224, 224)
            valid = False
        return pixel_values, self.image_ids[idx], self.lats[idx], self.lons[idx], valid


def extract_pass(clip_model, loader, device, pass_name):
    """Run one full pass through the dataset."""
    features = []
    ids = []
    lats = []
    lons = []
    skipped = 0

    t0 = time.time()
    with torch.no_grad():
        for batch_idx, (pixel_values, image_ids, batch_lats, batch_lons, valid) in enumerate(loader):
            pixel_values = pixel_values.to(device, non_blocking=True)

            clip_out = clip_model.get_image_features(pixel_values=pixel_values)
            if hasattr(clip_out, 'image_embeds'):
                feats = clip_out.image_embeds
            elif hasattr(clip_out, 'pooler_output'):
                feats = clip_out.pooler_output
            else:
                feats = clip_out

            feats = feats.cpu().numpy().astype(np.float32)
            valid_np = valid.numpy()
            skipped += int((~valid_np).sum())

            for i in range(len(feats)):
                if valid_np[i]:
                    features.append(feats[i])
                    ids.append(image_ids[i])
                    lats.append(float(batch_lats[i]))
                    lons.append(float(batch_lons[i]))

            if (batch_idx + 1) % 20 == 0:
                elapsed = time.time() - t0
                done = min((batch_idx + 1) * BATCH_SIZE, len(loader.dataset))
                print(f"  [{pass_name}] {done}/{len(loader.dataset)} | {elapsed:.0f}s")

    return np.stack(features), np.array(ids), np.array(lats), np.array(lons), skipped


def main():
    os.makedirs('models', exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    print("\nLoading GeoCLIP image encoder...")
    full_model = GeoCLIP()
    image_encoder = full_model.image_encoder
    image_processor = image_encoder.image_processor
    clip_model = image_encoder.CLIP
    clip_model.to(device).eval()

    del full_model, image_encoder
    torch.cuda.empty_cache()
    print("Ready on GPU!")

    df = pd.read_csv(TRAIN_CSV)
    existing = df['image_id'].apply(
        lambda x: os.path.exists(os.path.join(IMG_DIR, f"{x}.jpg"))
    )
    df = df[existing].reset_index(drop=True)
    print(f"\nTotal images: {len(df)}")
    print(f"Will make {N_AUGMENTS} augmented passes → {len(df) * N_AUGMENTS} total features")

    all_features = []
    all_ids = []
    all_lats = []
    all_lons = []
    total_skipped = 0
    grand_t0 = time.time()

    for aug_idx in range(N_AUGMENTS):
        print(f"\n{'='*50}")
        print(f"PASS {aug_idx+1}/{N_AUGMENTS} — Augmentation: {aug_idx}")
        print(f"{'='*50}")

        dataset = AugmentedDataset(df, IMG_DIR, image_processor, aug_idx)
        loader = DataLoader(
            dataset, batch_size=BATCH_SIZE, shuffle=False,
            num_workers=NUM_WORKERS, pin_memory=True
        )

        feats, ids, lats, lons, skipped = extract_pass(
            clip_model, loader, device, f'aug{aug_idx}'
        )

        all_features.append(feats)
        all_ids.append(ids)
        all_lats.append(lats)
        all_lons.append(lons)
        total_skipped += skipped

    # Concatenate all
    features = np.concatenate(all_features).astype(np.float32)
    ids_arr = np.concatenate(all_ids)
    lats_arr = np.concatenate(all_lats).astype(np.float32)
    lons_arr = np.concatenate(all_lons).astype(np.float32)

    print(f"\n{'='*50}")
    print(f"Total time: {time.time()-grand_t0:.0f}s")
    print(f"Features shape: {features.shape}")
    print(f"Total samples: {len(features)}")
    print(f"Skipped: {total_skipped}")

    np.savez(OUTPUT_FILE,
             features=features, lats=lats_arr,
             lons=lons_arr, image_ids=ids_arr)

    print(f"\nSaved to {OUTPUT_FILE}")
    print(f"File size: {os.path.getsize(OUTPUT_FILE) / 1e6:.1f} MB")


if __name__ == '__main__':
    main()