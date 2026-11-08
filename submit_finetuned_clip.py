"""
submit_finetuned_clip.py - Kaggle submission from fine-tuned CLIP
"""
import os
import csv
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
import open_clip
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


TEST_DIR      = 'test_images_sampled'
CKPT_PATH     = 'models/clip_finetuned.pth'
OUTPUT_CSV    = 'submission_finetuned_clip.csv'
IMG_SIZE      = 224
BATCH_SIZE    = 16
TOP_K         = 10
ALPHA         = 0.75


def latlon_to_xyz_np(lat, lon):
    lat_r = np.radians(lat); lon_r = np.radians(lon)
    return np.stack([
        np.cos(lat_r) * np.cos(lon_r),
        np.cos(lat_r) * np.sin(lon_r),
        np.sin(lat_r)
    ], axis=-1)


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

    def forward(self, image):
        feats = self.clip.encode_image(image).float()
        h = self.trunk(feats)
        return (
            self.cell_head(h),
            F.normalize(self.xyz_head(h), dim=-1, eps=1e-8),
            self.conf_head(h).squeeze(-1),
        )


class TestDataset(Dataset):
    def __init__(self, filenames, img_dir, transform):
        self.filenames = filenames
        self.img_dir = img_dir
        self.transform = transform
    def __len__(self):
        return len(self.filenames)
    def __getitem__(self, idx):
        fname = self.filenames[idx]
        try:
            image = Image.open(os.path.join(self.img_dir, fname)).convert('RGB')
            return self.transform(image), fname, True
        except Exception:
            return torch.zeros(3, IMG_SIZE, IMG_SIZE), fname, False


def main():
    device = torch.device('cuda')
    print(f"Device: {device}")

    print("\nLoading OpenAI CLIP ViT-L/14...")
    clip_model, _, _ = open_clip.create_model_and_transforms('ViT-L-14', pretrained='openai')

    model = CLIPGeoModel(clip_model, feat_dim=768, n_cells=75, dropout=0.4).to(device)

    print(f"Loading fine-tuned weights from {CKPT_PATH}...")
    ckpt = torch.load(CKPT_PATH, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    cell_latlon = ckpt['cell_latlon']
    print(f"  Val median: {ckpt['best_median']:.1f} km")

    cell_xyz_np = latlon_to_xyz_np(cell_latlon[:, 0], cell_latlon[:, 1]).astype(np.float32)
    cell_xyz_t = torch.from_numpy(cell_xyz_np).to(device)

    IMAGENET_MEAN = [0.48145466, 0.4578275, 0.40821073]
    IMAGENET_STD  = [0.26862954, 0.26130258, 0.27577711]
    val_transform = transforms.Compose([
        transforms.Resize(int(IMG_SIZE * 1.14)),
        transforms.CenterCrop(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    filenames = sorted([f for f in os.listdir(TEST_DIR) if f.lower().endswith('.jpg')])
    print(f"\nTest: {len(filenames)}")

    dataset = TestDataset(filenames, TEST_DIR, val_transform)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)

    all_ids, all_lats, all_lons, all_radii = [], [], [], []
    t0 = time.time()

    with torch.no_grad():
        for batch_idx, (images, fnames, valid) in enumerate(loader):
            images = images.to(device, non_blocking=True)

            # TTA: original + horizontal flip
            cell_logits1, pred_xyz1, log_r1 = model(images)
            cell_logits2, pred_xyz2, log_r2 = model(torch.flip(images, dims=[3]))
            cell_logits = (cell_logits1 + cell_logits2) / 2
            pred_xyz = F.normalize(pred_xyz1 + pred_xyz2, dim=-1)
            log_r = (log_r1 + log_r2) / 2

            probs = F.softmax(cell_logits, dim=-1)
            top_p, top_i = torch.topk(probs, k=TOP_K, dim=-1)
            top_p = top_p / top_p.sum(dim=-1, keepdim=True)
            centers = cell_xyz_t[top_i]
            cell_xyz = F.normalize(torch.sum(centers * top_p.unsqueeze(-1), dim=1), dim=-1)
            final_xyz = F.normalize(ALPHA * cell_xyz + (1 - ALPHA) * pred_xyz, dim=-1)

            lat = torch.rad2deg(torch.asin(torch.clamp(final_xyz[:, 2], -1, 1))).cpu().numpy()
            lon = torch.rad2deg(torch.atan2(final_xyz[:, 1], final_xyz[:, 0])).cpu().numpy()
            radii = torch.expm1(log_r.clamp(max=11.0)).cpu().numpy()
            radii = np.clip(radii, 50.0, 5000.0)

            valid_np = valid.numpy()
            for i in range(len(fnames)):
                if valid_np[i]:
                    all_ids.append(fnames[i])
                    all_lats.append(float(lat[i]))
                    all_lons.append(float(lon[i]))
                    all_radii.append(float(radii[i]))

            if (batch_idx + 1) % 5 == 0:
                print(f"  {len(all_ids)}/{len(filenames)} | {time.time()-t0:.0f}s")

    with open(OUTPUT_CSV, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['image_id', 'pred_lat', 'pred_lon', 'pred_radius_km'])
        for i, la, lo, r in zip(all_ids, all_lats, all_lons, all_radii):
            w.writerow([i, f"{la:.6f}", f"{lo:.6f}", f"{r:.2f}"])

    radii_arr = np.array(all_radii)
    print(f"\nWrote {len(all_ids)} to {OUTPUT_CSV}")
    print(f"Radius: med={np.median(radii_arr):.0f} mean={radii_arr.mean():.0f}")


if __name__ == '__main__':
    main()