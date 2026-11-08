"""
submit_multiscale_w07.py - Multi-Scale (No-Flip) TTA + w=0.70 Country Prior
Preserves driving side, road signs, and spatial orientation.
Runs in ~60 seconds on GPU.
"""

import os
import csv
import time
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from geoclip import GeoCLIP
import reverse_geocoder as rg


TEST_DIR     = 'test_images_sampled'
ADAPTER_PATH = 'models/adapter_combined.pth'
COUNTRY_PATH = 'models/country_classifier_v2.pth'
BATCH_SIZE   = 32
WEIGHT       = 0.70  # Our proven optimal country weight

EARTH_RADIUS_KM = 6371.0


def latlon_to_xyz_np(lat, lon):
    lat_r = np.radians(lat); lon_r = np.radians(lon)
    return np.stack([
        np.cos(lat_r) * np.cos(lon_r),
        np.cos(lat_r) * np.sin(lon_r),
        np.sin(lat_r)
    ], axis=-1)


def xyz_to_latlon(xyz):
    xyz = xyz / np.clip(np.linalg.norm(xyz, axis=-1, keepdims=True), 1e-8, None)
    return (
        np.degrees(np.arcsin(np.clip(xyz[..., 2], -1, 1))),
        np.degrees(np.arctan2(xyz[..., 1], xyz[..., 0]))
    )


class AdapterV2(nn.Module):
    def __init__(self, feat_dim=768, n_cells=75, dropout=0.4):
        super().__init__()
        self.n_cells = n_cells
        self.trunk = nn.Sequential(
            nn.LayerNorm(feat_dim), nn.Dropout(dropout),
            nn.Linear(feat_dim, 384), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(384, 192), nn.GELU(), nn.Dropout(dropout * 0.5),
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


class CountryClassifierV2(nn.Module):
    def __init__(self, feat_dim=768, n_countries=100, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(feat_dim), nn.Dropout(dropout),
            nn.Linear(feat_dim, 768), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(768, 384), nn.GELU(), nn.Dropout(dropout * 0.5),
            nn.Linear(384, n_countries),
        )
    def forward(self, x):
        return self.net(x)


class MultiScaleTestDataset(Dataset):
    """Loads image at standard 224x224 AND zoomed 224x224 (no flip!)"""
    def __init__(self, filenames, img_dir, processor):
        self.filenames = filenames
        self.img_dir = img_dir
        self.processor = processor
        self.zoom_crop = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
        ])

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        fname = self.filenames[idx]
        try:
            image = Image.open(os.path.join(self.img_dir, fname)).convert('RGB')
            
            # Scale 1: Standard
            pv1 = self.processor(images=image, return_tensors="pt")["pixel_values"].squeeze(0)
            
            # Scale 2: Center Zoomed
            img_zoomed = self.zoom_crop(image)
            pv2 = self.processor(images=img_zoomed, return_tensors="pt")["pixel_values"].squeeze(0)
            
            return pv1, pv2, fname, True
        except Exception:
            dummy = torch.zeros(3, 224, 224)
            return dummy, dummy, fname, False


def extract_clip_features(out, model):
    if torch.is_tensor(out):
        f = out
    elif hasattr(out, 'image_embeds'):
        f = out.image_embeds
    elif hasattr(out, 'image_features'):
        f = out.image_features
    elif hasattr(out, 'pooler_output'):
        f = out.pooler_output
    else:
        f = out[0]
        
    if f.shape[-1] != 768 and hasattr(model, 'visual_projection'):
        f = model.visual_projection(f)
    return f


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"⚡ Device: {device}")

    # Fallback check for test dir
    test_dir = TEST_DIR
    if not os.path.exists(test_dir):
        if os.path.exists('test_images'):
            test_dir = 'test_images'
        elif os.path.exists('test'):
            test_dir = 'test'

    print(f"📁 Using Test Directory: {test_dir}")

    # Load Adapter
    ac = torch.load(ADAPTER_PATH, map_location=device, weights_only=False)
    n_cells = ac['n_cells']
    cell_latlon = ac['cell_latlon']
    adapter = AdapterV2(768, n_cells, ac.get('dropout', 0.4))
    adapter.load_state_dict(ac['model_state_dict'])
    adapter.to(device).eval()

    # Load Country Classifier
    cc = torch.load(COUNTRY_PATH, map_location=device, weights_only=False)
    country_list = cc['country_list']
    country_to_idx = {c: i for i, c in enumerate(country_list)}
    country_model = CountryClassifierV2(768, cc['n_classes'], cc['dropout'])
    country_model.load_state_dict(cc['model_state_dict'])
    country_model.to(device).eval()

    # Map Cells to Countries
    cell_coords = [(cell_latlon[i, 0], cell_latlon[i, 1]) for i in range(n_cells)]
    cell_countries = [r['cc'] for r in rg.search(cell_coords, mode=1)]
    cell_to_country_idx = [country_to_idx.get(c, country_to_idx.get('OTHER', -1)) for c in cell_countries]
    cell_to_country_idx_t = torch.tensor(cell_to_country_idx, device=device)

    cell_xyz_np = latlon_to_xyz_np(cell_latlon[:, 0], cell_latlon[:, 1]).astype(np.float32)
    cell_xyz_t = torch.from_numpy(cell_xyz_np).to(device)

    # Load CLIP
    print("🧠 Loading CLIP (Multi-Scale No-Flip)...")
    full = GeoCLIP()
    processor = full.image_encoder.image_processor
    clip_model = full.image_encoder.CLIP.to(device).eval()
    del full
    torch.cuda.empty_cache()

    filenames = sorted([f for f in os.listdir(test_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
    dataset = MultiScaleTestDataset(filenames, test_dir, processor)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)

    all_cell_probs = []
    all_country_probs = []
    all_pred_xyz = []
    all_log_r = []
    all_valid_ids = []

    print("🔮 Extracting Multi-Scale Features...")
    t0 = time.time()

    with torch.no_grad():
        for pv1, pv2, fnames, valid in loader:
            pv1 = pv1.to(device, non_blocking=True)
            pv2 = pv2.to(device, non_blocking=True)

            # CLIP Embeddings for both scales
            out1 = clip_model.get_image_features(pixel_values=pv1)
            out2 = clip_model.get_image_features(pixel_values=pv2)
            
            f1 = extract_clip_features(out1, clip_model)
            f2 = extract_clip_features(out2, clip_model)
            
            # Multi-scale blend (60% full view, 40% zoomed)
            feats = F.normalize(0.6 * f1 + 0.4 * f2, dim=-1)

            c_logits, p_xyz, l_r = adapter(feats)
            cnt_logits = country_model(feats)

            c_probs = F.softmax(c_logits, dim=-1)
            cnt_probs = F.softmax(cnt_logits, dim=-1)

            valid_np = valid.numpy()
            for i in range(len(fnames)):
                if valid_np[i]:
                    all_cell_probs.append(c_probs[i].cpu())
                    all_country_probs.append(cnt_probs[i].cpu())
                    all_pred_xyz.append(p_xyz[i].cpu())
                    all_log_r.append(l_r[i].cpu())
                    all_valid_ids.append(fnames[i])

    all_cell_probs = torch.stack(all_cell_probs)
    all_country_probs = torch.stack(all_country_probs)
    all_pred_xyz = torch.stack(all_pred_xyz)
    all_log_r = torch.stack(all_log_r)

    valid_cells_mask = (cell_to_country_idx_t >= 0).cpu()

    candidates = [
        ('submission_multiscale_alpha75.csv', 0.70, 0.75, 10),
        ('submission_multiscale_alpha80.csv', 0.70, 0.80, 10),
    ]

    for out_name, weight, alpha, top_k in candidates:
        cell_country_probs = all_country_probs[:, cell_to_country_idx_t.clamp(min=0).cpu()]
        cell_country_probs = cell_country_probs * valid_cells_mask.float().unsqueeze(0)

        adjusted = all_cell_probs * (cell_country_probs ** weight + 1e-8)
        adjusted = adjusted / adjusted.sum(dim=-1, keepdim=True)

        top_p, top_i = torch.topk(adjusted, k=top_k, dim=-1)
        top_p = top_p / top_p.sum(dim=-1, keepdim=True)

        centers = cell_xyz_t.cpu()[top_i]
        cell_xyz = F.normalize(torch.sum(centers * top_p.unsqueeze(-1), dim=1), dim=-1)
        final_xyz = F.normalize(alpha * cell_xyz + (1.0 - alpha) * all_pred_xyz, dim=-1)

        lat, lon = xyz_to_latlon(final_xyz)
        radii = torch.expm1(all_log_r.clamp(max=11.0)).numpy()
        radii = np.clip(radii, 50.0, 5000.0)

        with open(out_name, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['image_id', 'pred_lat', 'pred_lon', 'pred_radius_km'])
            for img_id, la, lo, r in zip(all_valid_ids, lat, lon, radii):
                w.writerow([img_id, f"{la:.6f}", f"{lo:.6f}", f"{r:.2f}"])

        print(f"💾 Generated {out_name} | Weight: {weight} | Alpha: {alpha} | Top_K: {top_k}")

    print(f"\n✨ Multi-scale execution done in {time.time()-t0:.1f}s!")

if __name__ == '__main__':
    main()