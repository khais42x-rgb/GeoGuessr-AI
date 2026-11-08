"""
Extract DINOv2 features from test images (fast).
Also extract from training set for retrieval.
"""
import os
import time
import torch
import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


TEST_DIR      = 'test_images_sampled'
TRAIN_CSV     = 'noised_dataset/ground_truth_coordinates.csv'
TRAIN_IMG_DIR = 'noised_dataset/images'
OUT_TEST      = 'models/dinov2_test_features.npz'
OUT_TRAIN     = 'models/dinov2_train_features.npz'
BATCH_SIZE    = 16


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

transform = transforms.Compose([
    transforms.Resize(224),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


class ImageDataset(Dataset):
    def __init__(self, image_ids, img_dir, add_ext=True):
        self.image_ids = image_ids
        self.img_dir = img_dir
        self.add_ext = add_ext
    def __len__(self):
        return len(self.image_ids)
    def __getitem__(self, idx):
        img_id = self.image_ids[idx]
        fname = f"{img_id}.jpg" if self.add_ext else img_id
        img_path = os.path.join(self.img_dir, fname)
        try:
            image = Image.open(img_path).convert('RGB')
            return transform(image), img_id, True
        except Exception:
            return torch.zeros(3, 224, 224), img_id, False


def extract(model, image_ids, img_dir, device, add_ext=True):
    dataset = ImageDataset(image_ids, img_dir, add_ext=add_ext)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)

    features = []
    valid_ids = []
    t0 = time.time()

    with torch.no_grad():
        for i, (imgs, ids, valid) in enumerate(loader):
            imgs = imgs.to(device, non_blocking=True)
            out = model.forward_features(imgs)
            if isinstance(out, dict):
                feats = out['x_norm_clstoken']
            else:
                feats = out[:, 0]
            feats = feats.cpu().numpy().astype(np.float32)

            for j in range(len(ids)):
                if valid[j]:
                    features.append(feats[j])
                    valid_ids.append(ids[j])

            if (i + 1) % 50 == 0:
                done = len(valid_ids)
                print(f"  {done}/{len(dataset)} | {time.time()-t0:.0f}s")

    return np.stack(features), valid_ids


def main():
    os.makedirs('models', exist_ok=True)
    device = torch.device('cuda')

    print("Loading DINOv2-Small...")
    model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14', pretrained=True, trust_repo=True)
    model = model.to(device).eval()
    print("Ready!")

    # Test images
    print("\nExtracting TEST features...")
    test_files = sorted([f for f in os.listdir(TEST_DIR) if f.lower().endswith('.jpg')])
    test_feats, test_ids = extract(model, test_files, TEST_DIR, device, add_ext=False)
    np.savez(OUT_TEST, features=test_feats, image_ids=np.array(test_ids))
    print(f"Saved {OUT_TEST}: {test_feats.shape}")

    # Training images
    print("\nExtracting TRAIN features (this takes ~15 min)...")
    train_df = pd.read_csv(TRAIN_CSV)
    train_ids = train_df['image_id'].values
    train_feats, valid_ids = extract(model, train_ids, TRAIN_IMG_DIR, device, add_ext=True)

    # Get lats/lons for valid images
    id_to_coord = dict(zip(train_df['image_id'], zip(train_df['latitude'], train_df['longitude'])))
    lats = np.array([id_to_coord[i][0] for i in valid_ids], dtype=np.float32)
    lons = np.array([id_to_coord[i][1] for i in valid_ids], dtype=np.float32)

    np.savez(OUT_TRAIN, features=train_feats, image_ids=np.array(valid_ids), lats=lats, lons=lons)
    print(f"Saved {OUT_TRAIN}: {train_feats.shape}")


if __name__ == '__main__':
    main()