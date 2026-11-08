"""
Extract DINOv2 features from 250k external OSV5M images.
Long-running: ~4 hours.
"""
import os
import time
import torch
import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


CSV_PATH   = 'external_data/osv5m_coords.csv'
IMG_DIR    = 'external_data/osv5m_images'
OUTPUT     = 'models/dinov2_external_features.npz'
BATCH_SIZE = 16


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

transform = transforms.Compose([
    transforms.Resize(224),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


class ImageDataset(Dataset):
    def __init__(self, df, img_dir):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.image_ids = df['image_id'].values
        self.lats = df['latitude'].values.astype(np.float32)
        self.lons = df['longitude'].values.astype(np.float32)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img_path = os.path.join(self.img_dir, f"{self.image_ids[idx]}.jpg")
        try:
            image = Image.open(img_path).convert('RGB')
            return transform(image), self.image_ids[idx], self.lats[idx], self.lons[idx], True
        except Exception:
            return torch.zeros(3, 224, 224), self.image_ids[idx], self.lats[idx], self.lons[idx], False


def main():
    os.makedirs('models', exist_ok=True)
    device = torch.device('cuda')
    print(f"Device: {device}")

    print("Loading DINOv2-Small...")
    model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14',
                          pretrained=True, trust_repo=True)
    model = model.to(device).eval()
    print("Ready!")

    df = pd.read_csv(CSV_PATH)
    existing = df['image_id'].apply(
        lambda x: os.path.exists(os.path.join(IMG_DIR, f"{x}.jpg"))
    )
    df = df[existing].reset_index(drop=True)
    print(f"\nProcessing {len(df)} images...")

    dataset = ImageDataset(df, IMG_DIR)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False,
                        num_workers=0, pin_memory=True)

    features_list = []
    ids_list = []
    lats_list = []
    lons_list = []
    t0 = time.time()

    with torch.no_grad():
        for batch_idx, (imgs, ids, lats, lons, valid) in enumerate(loader):
            imgs = imgs.to(device, non_blocking=True)
            out = model.forward_features(imgs)
            if isinstance(out, dict):
                feats = out['x_norm_clstoken']
            else:
                feats = out[:, 0]
            feats = feats.cpu().numpy().astype(np.float32)

            valid_np = valid.numpy()
            for i in range(len(ids)):
                if valid_np[i]:
                    features_list.append(feats[i])
                    ids_list.append(ids[i])
                    lats_list.append(float(lats[i]))
                    lons_list.append(float(lons[i]))

            if (batch_idx + 1) % 50 == 0:
                elapsed = time.time() - t0
                done = min((batch_idx + 1) * BATCH_SIZE, len(dataset))
                eta = elapsed / max(done, 1) * (len(dataset) - done)
                print(f"  {done}/{len(dataset)} | {elapsed:.0f}s | eta {eta:.0f}s | {done/elapsed:.0f} img/s")

    features = np.stack(features_list).astype(np.float32)
    np.savez(OUTPUT,
             features=features,
             lats=np.array(lats_list, dtype=np.float32),
             lons=np.array(lons_list, dtype=np.float32),
             image_ids=np.array(ids_list))

    print(f"\n{'='*50}")
    print(f"Done in {time.time()-t0:.0f}s")
    print(f"Features shape: {features.shape}")
    print(f"Saved to {OUTPUT}")


if __name__ == '__main__':
    main()