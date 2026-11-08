"""
Country prior submission using the V2 country classifier (80% accuracy).
Uses adapter_combined + country_classifier_v2 prior at optimal weight.
"""
import os
import csv
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
from PIL import Image
from geoclip import GeoCLIP
from torch.utils.data import Dataset, DataLoader
import reverse_geocoder as rg


TEST_DIR      = 'test_images_sampled'
ADAPTER_PATH  = 'models/adapter_combined.pth'
COUNTRY_PATH  = 'models/country_classifier_v2.pth'
OUTPUT_CSV_PREFIX = 'submission_country_prior_v2'
BATCH_SIZE    = 32
TOP_K         = 10
ALPHA         = 0.75

# Try same optimal weight first
WEIGHTS_TO_TEST = [0.75, 0.80]


def latlon_to_xyz_np(lat, lon):
    lat_r = np.radians(lat); lon_r = np.radians(lon)
    return np.stack([
        np.cos(lat_r) * np.cos(lon_r),
        np.cos(lat_r) * np.sin(lon_r),
        np.sin(lat_r)
    ], axis=-1)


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


class TestDataset(Dataset):
    def __init__(self, filenames, img_dir, processor):
        self.filenames = filenames
        self.img_dir = img_dir
        self.processor = processor
    def __len__(self):
        return len(self.filenames)
    def __getitem__(self, idx):
        fname = self.filenames[idx]
        try:
            image = Image.open(os.path.join(self.img_dir, fname)).convert('RGB')
            pv = self.processor(images=image, return_tensors="pt")["pixel_values"].squeeze(0)
            return pv, fname, True
        except Exception:
            return torch.zeros(3, 224, 224), fname, False


def main():
    device = torch.device('cuda')
    print(f"Device: {device}")

    # Load adapter
    print(f"\nLoading adapter...")
    ac = torch.load(ADAPTER_PATH, map_location=device, weights_only=False)
    n_cells = ac['n_cells']
    cell_latlon = ac['cell_latlon']
    adapter = AdapterV2(768, n_cells, ac.get('dropout', 0.4))
    adapter.load_state_dict(ac['model_state_dict'])
    adapter.to(device).eval()

    # Load country classifier v2
    print(f"Loading country classifier v2...")
    cc = torch.load(COUNTRY_PATH, map_location=device, weights_only=False)
    country_list = cc['country_list']
    country_to_idx = {c: i for i, c in enumerate(country_list)}
    country_model = CountryClassifierV2(768, cc['n_classes'], cc['dropout'])
    country_model.load_state_dict(cc['model_state_dict'])
    country_model.to(device).eval()
    print(f"  Country val acc: {cc['best_val_acc']:.1f}%, {cc['n_classes']} classes")

    # Map cells to countries
    print(f"Mapping cells to countries...")
    cell_coords = [(cell_latlon[i, 0], cell_latlon[i, 1]) for i in range(n_cells)]
    cell_countries = [r['cc'] for r in rg.search(cell_coords, mode=1)]
    cell_to_country_idx = []
    for c in cell_countries:
        if c in country_to_idx:
            cell_to_country_idx.append(country_to_idx[c])
        elif 'OTHER' in country_to_idx:
            cell_to_country_idx.append(country_to_idx['OTHER'])
        else:
            cell_to_country_idx.append(-1)
    cell_to_country_idx_t = torch.tensor(cell_to_country_idx, device=device)

    cell_xyz_np = latlon_to_xyz_np(cell_latlon[:, 0], cell_latlon[:, 1]).astype(np.float32)
    cell_xyz_t = torch.from_numpy(cell_xyz_np).to(device)

    # CLIP encoder
    print("Loading CLIP encoder...")
    full = GeoCLIP()
    processor = full.image_encoder.image_processor
    clip_model = full.image_encoder.CLIP.to(device).eval()
    del full
    torch.cuda.empty_cache()

    # Extract everything ONCE
    filenames = sorted([f for f in os.listdir(TEST_DIR) if f.lower().endswith('.jpg')])
    dataset = TestDataset(filenames, TEST_DIR, processor)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)

    all_cell_probs = []
    all_country_probs = []
    all_pred_xyz = []
    all_log_r = []
    all_valid_ids = []
    print("\nExtracting predictions...")

    with torch.no_grad():
        for pv, fnames, valid in loader:
            pv = pv.to(device, non_blocking=True)
            clip_out = clip_model.get_image_features(pixel_values=pv)
            feats = clip_out.image_embeds if hasattr(clip_out, 'image_embeds') else (
                clip_out.pooler_output if hasattr(clip_out, 'pooler_output') else clip_out)

            cell_logits, pred_xyz, log_r = adapter(feats)
            cell_probs = F.softmax(cell_logits, dim=-1)
            country_logits = country_model(feats)
            country_probs = F.softmax(country_logits, dim=-1)

            valid_np = valid.numpy()
            for i in range(len(fnames)):
                if valid_np[i]:
                    all_cell_probs.append(cell_probs[i].cpu())
                    all_country_probs.append(country_probs[i].cpu())
                    all_pred_xyz.append(pred_xyz[i].cpu())
                    all_log_r.append(log_r[i].cpu())
                    all_valid_ids.append(fnames[i])

    all_cell_probs = torch.stack(all_cell_probs)
    all_country_probs = torch.stack(all_country_probs)
    all_pred_xyz = torch.stack(all_pred_xyz)
    all_log_r = torch.stack(all_log_r)
    print(f"Got {len(all_valid_ids)} predictions")

    # Generate for each weight
    valid_cells_mask = (cell_to_country_idx_t >= 0).cpu()

    for weight in WEIGHTS_TO_TEST:
        output_csv = f'{OUTPUT_CSV_PREFIX}_w{weight}.csv'

        cell_country_probs = all_country_probs[:, cell_to_country_idx_t.clamp(min=0).cpu()]
        cell_country_probs = cell_country_probs * valid_cells_mask.float().unsqueeze(0)

        adjusted = all_cell_probs * (cell_country_probs ** weight + 1e-8)
        adjusted = adjusted / adjusted.sum(dim=-1, keepdim=True)

        top_p, top_i = torch.topk(adjusted, k=TOP_K, dim=-1)
        top_p = top_p / top_p.sum(dim=-1, keepdim=True)
        centers = cell_xyz_t.cpu()[top_i]
        cell_xyz = F.normalize(torch.sum(centers * top_p.unsqueeze(-1), dim=1), dim=-1)
        final_xyz = F.normalize(ALPHA * cell_xyz + (1 - ALPHA) * all_pred_xyz, dim=-1)

        lat = torch.rad2deg(torch.asin(torch.clamp(final_xyz[:, 2], -1, 1))).numpy()
        lon = torch.rad2deg(torch.atan2(final_xyz[:, 1], final_xyz[:, 0])).numpy()
        radii = torch.expm1(all_log_r.clamp(max=11.0)).numpy()
        radii = np.clip(radii, 50.0, 5000.0)

        with open(output_csv, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['image_id', 'pred_lat', 'pred_lon', 'pred_radius_km'])
            for i, la, lo, r in zip(all_valid_ids, lat, lon, radii):
                w.writerow([i, f"{la:.6f}", f"{lo:.6f}", f"{r:.2f}"])

        print(f"  weight={weight}: saved {output_csv}")


if __name__ == '__main__':
    main()