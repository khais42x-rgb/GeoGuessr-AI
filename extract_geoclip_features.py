"""
extract_geoclip_features.py - GPU version with Windows multiprocessing fix
"""
import os
import time
import torch
import numpy as np
import pandas as pd
from PIL import Image
from geoclip import GeoCLIP
from torch.utils.data import Dataset, DataLoader


TRAIN_CSV     = 'noised_dataset/ground_truth_coordinates.csv'
IMG_DIR       = 'noised_dataset/images'
OUTPUT_FILE   = 'models/geoclip_train_features.npz'
BATCH_SIZE    = 32
NUM_WORKERS   = 0     # <-- 0 avoids the Windows multiprocessing issue entirely


class ImageDataset(Dataset):
    def __init__(self, df, img_dir, processor):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.processor = processor
        self.image_ids = df['image_id'].values
        self.lats = df['latitude'].values.astype(np.float32)
        self.lons = df['longitude'].values.astype(np.float32)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img_path = os.path.join(self.img_dir, f"{self.image_ids[idx]}.jpg")
        try:
            image = Image.open(img_path).convert('RGB')
            pixel_values = self.processor(images=image, return_tensors="pt")["pixel_values"]
            pixel_values = pixel_values.squeeze(0)
            valid = True
        except Exception:
            pixel_values = torch.zeros(3, 224, 224)
            valid = False
        return pixel_values, self.image_ids[idx], self.lats[idx], self.lons[idx], valid


def main():
    os.makedirs('models', exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    print("Loading GeoCLIP image encoder...")
    full_model = GeoCLIP()
    image_encoder = full_model.image_encoder
    image_processor = image_encoder.image_processor
    clip_model = image_encoder.CLIP

    clip_model.to(device)
    clip_model.eval()

    del full_model, image_encoder
    torch.cuda.empty_cache()
    print("Ready on GPU!")

    df = pd.read_csv(TRAIN_CSV)
    print(f"\nTotal images: {len(df)}")

    existing = df['image_id'].apply(
        lambda x: os.path.exists(os.path.join(IMG_DIR, f"{x}.jpg"))
    )
    df = df[existing].reset_index(drop=True)
    print(f"Images found on disk: {len(df)}")

    dataset = ImageDataset(df, IMG_DIR, image_processor)
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )

    features_list, lats_list, lons_list, ids_list = [], [], [], []
    skipped = 0
    t0 = time.time()

    with torch.no_grad():
        for batch_idx, (pixel_values, image_ids, lats, lons, valid) in enumerate(loader):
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
                    features_list.append(feats[i])
                    ids_list.append(image_ids[i])
                    lats_list.append(float(lats[i]))
                    lons_list.append(float(lons[i]))

            if (batch_idx + 1) % 20 == 0:
                elapsed = time.time() - t0
                done = min((batch_idx + 1) * BATCH_SIZE, len(dataset))
                eta = elapsed / max(done, 1) * (len(dataset) - done)
                print(f"  {done}/{len(dataset)} | elapsed {elapsed:.0f}s | "
                      f"eta {eta:.0f}s | {done/elapsed:.0f} img/s")

    features = np.stack(features_list).astype(np.float32)
    lats_arr = np.array(lats_list, dtype=np.float32)
    lons_arr = np.array(lons_list, dtype=np.float32)
    ids_arr = np.array(ids_list)

    print(f"\n{'='*50}")
    print(f"Done in {time.time()-t0:.0f}s")
    print(f"Features shape: {features.shape}")
    print(f"Skipped: {skipped}")

    np.savez(OUTPUT_FILE,
             features=features, lats=lats_arr,
             lons=lons_arr, image_ids=ids_arr)

    print(f"Saved to {OUTPUT_FILE}")
    print(f"File size: {os.path.getsize(OUTPUT_FILE) / 1e6:.1f} MB")


if __name__ == '__main__':
    main()