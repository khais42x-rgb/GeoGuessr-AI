"""
Extract ViT-H-14 (LAION-2B) features from training images.
FP16 for VRAM efficiency. ~15-20 min on RTX 4050.
"""
import os
import time
import torch
import numpy as np
import pandas as pd
from PIL import Image
import open_clip
from torch.utils.data import Dataset, DataLoader


TRAIN_CSV     = 'noised_dataset/ground_truth_coordinates.csv'
IMG_DIR       = 'noised_dataset/images'
OUTPUT_FILE   = 'models/openclip_h14_features.npz'
BATCH_SIZE    = 8       # ViT-H is bigger, use smaller batch
NUM_WORKERS   = 0


class ImageDataset(Dataset):
    def __init__(self, df, img_dir, preprocess):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.preprocess = preprocess
        self.image_ids = df['image_id'].values
        self.lats = df['latitude'].values.astype(np.float32)
        self.lons = df['longitude'].values.astype(np.float32)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img_path = os.path.join(self.img_dir, f"{self.image_ids[idx]}.jpg")
        try:
            image = Image.open(img_path).convert('RGB')
            pv = self.preprocess(image)
            valid = True
        except Exception:
            pv = torch.zeros(3, 224, 224)
            valid = False
        return pv, self.image_ids[idx], self.lats[idx], self.lons[idx], valid


def main():
    os.makedirs('models', exist_ok=True)
    device = torch.device('cuda')
    print(f"Device: {device}")

    print("\nLoading ViT-H-14 (LAION-2B)...")
    model, _, preprocess = open_clip.create_model_and_transforms(
        'ViT-H-14', pretrained='laion2b_s32b_b79k'
    )
    model = model.half().to(device).eval()
    print(f"Model loaded (FP16). Feature dim: 1024")

    df = pd.read_csv(TRAIN_CSV)
    existing = df['image_id'].apply(
        lambda x: os.path.exists(os.path.join(IMG_DIR, f"{x}.jpg"))
    )
    df = df[existing].reset_index(drop=True)
    print(f"\nProcessing {len(df)} images...")

    dataset = ImageDataset(df, IMG_DIR, preprocess)
    loader = DataLoader(
        dataset, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=True
    )

    features_list = []
    ids_list = []
    lats_list = []
    lons_list = []
    skipped = 0
    t0 = time.time()

    with torch.no_grad():
        for batch_idx, (pv, image_ids, lats, lons, valid) in enumerate(loader):
            pv = pv.to(device, non_blocking=True).half()

            feats = model.encode_image(pv)
            feats = feats.float().cpu().numpy()

            valid_np = valid.numpy()
            skipped += int((~valid_np).sum())

            for i in range(len(feats)):
                if valid_np[i]:
                    features_list.append(feats[i])
                    ids_list.append(image_ids[i])
                    lats_list.append(float(lats[i]))
                    lons_list.append(float(lons[i]))

            if (batch_idx + 1) % 50 == 0:
                elapsed = time.time() - t0
                done = min((batch_idx + 1) * BATCH_SIZE, len(dataset))
                eta = elapsed / max(done, 1) * (len(dataset) - done)
                print(f"  {done}/{len(dataset)} | {elapsed:.0f}s | eta {eta:.0f}s | "
                      f"{done/elapsed:.0f} img/s")

    features = np.stack(features_list).astype(np.float32)
    lats_arr = np.array(lats_list, dtype=np.float32)
    lons_arr = np.array(lons_list, dtype=np.float32)
    ids_arr = np.array(ids_list)

    print(f"\n{'='*50}")
    print(f"Total time: {time.time()-t0:.0f}s")
    print(f"Features shape: {features.shape}")
    print(f"Skipped: {skipped}")

    np.savez(OUTPUT_FILE,
             features=features, lats=lats_arr,
             lons=lons_arr, image_ids=ids_arr)

    print(f"\nSaved to {OUTPUT_FILE}")
    print(f"File size: {os.path.getsize(OUTPUT_FILE) / 1e6:.1f} MB")


if __name__ == '__main__':
    main()