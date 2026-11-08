"""
inference.py - Offline prediction supporting ResNet or DINOv2

For DINOv2: we load the architecture from torch hub cache
(which is already local), then load OUR trained weights from
the .pth file. No downloads happen.
"""

import os
import csv
import time
import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader

from model import GeoModel, decode_predictions
from dataset import GeoTestDataset
from utils import (latlon_to_xyz, xyz_to_latlon_torch,
                   haversine_np, summarize_errors)


def load_model_offline(checkpoint_path, device):
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"\nCheckpoint not found: {checkpoint_path}"
            f"\nTrain first: python train.py\n"
        )

    ckpt = torch.load(checkpoint_path, map_location=device,
                      weights_only=False)

    # For DINOv2, we still need pretrained=True to load the architecture
    # from torch hub cache (which is already local, no download).
    # Then we OVERWRITE those weights with our trained checkpoint.
    is_dinov2 = 'dinov2' in ckpt.get('backbone', '')

    model = GeoModel(
        n_cells    = ckpt['n_cells'],
        backbone   = ckpt['backbone'],
        pretrained = is_dinov2,   # DINOv2: load arch from cache
        dropout    = ckpt.get('dropout', 0.3),
    )

    # Load our fine-tuned weights (overwrites the backbone init)
    model.load_state_dict(ckpt['model_state_dict'])
    model.to(device).eval()

    cell_latlon = ckpt['cell_latlon']
    cell_xyz = torch.from_numpy(
        latlon_to_xyz(cell_latlon[:, 0],
                      cell_latlon[:, 1]).astype(np.float32)
    ).to(device)

    meta = {
        'cell_xyz':     cell_xyz,
        'top_k':        ckpt.get('top_k', 5),
        'alpha':        ckpt.get('alpha', 0.7),
        'temperature':  ckpt.get('temperature', 1.0),
        'radius_scale': ckpt.get('radius_scale', 1.0),
        'img_size':     ckpt.get('img_size', 224),
    }

    vr = ckpt.get('val_results', {})
    print(f"Loaded checkpoint from epoch {ckpt.get('epoch','?')}")
    print(f"  backbone:     {ckpt['backbone']}")
    print(f"  cells:        {ckpt['n_cells']}")
    print(f"  val median:   {vr.get('median_km', float('nan')):.1f} km")
    print(f"  radius scale: {meta['radius_scale']:.3f}")

    return model, meta


@torch.no_grad()
def run_inference(checkpoint, test_dir, output_csv,
                  batch_size=64, num_workers=4, tta=True):

    print("=" * 58)
    print("GeoGuessr AI - Kaggle Submission Generator")
    print("=" * 58)
    print("Offline: no network calls, weights loaded from local files.\n")

    device = torch.device('cuda' if torch.cuda.is_available()
                          else 'cpu')
    print(f"Device: {device}\n")

    model, meta = load_model_offline(checkpoint, device)

    dataset = GeoTestDataset(test_dir, img_size=meta['img_size'])
    loader  = DataLoader(
        dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )

    ids, lats, lons, radii = [], [], [], []
    t0 = time.time()

    for bi, (images, image_ids) in enumerate(loader):
        images = images.to(device, non_blocking=True)

        logits, xyz, log_r = model(images)

        if tta:
            logits2, xyz2, log_r2 = model(torch.flip(images, dims=[3]))
            logits = (logits + logits2) / 2
            xyz    = torch.nn.functional.normalize(xyz + xyz2, dim=-1)
            log_r  = (log_r + log_r2) / 2

        final_xyz, radius = decode_predictions(
            logits.float(), xyz.float(), log_r.float(),
            meta['cell_xyz'],
            top_k        = meta['top_k'],
            alpha        = meta['alpha'],
            radius_scale = meta['radius_scale'],
            temperature  = meta['temperature'],
        )

        lat, lon = xyz_to_latlon_torch(final_xyz)

        ids.extend(list(image_ids))
        lats.extend(lat.cpu().numpy().tolist())
        lons.extend(lon.cpu().numpy().tolist())
        radii.extend(radius.cpu().numpy().tolist())

        if (bi + 1) % 5 == 0:
            done = len(ids)
            print(f"  {done}/{len(dataset)} "
                  f"({done/(time.time()-t0):.0f} img/s)")

    elapsed = time.time() - t0
    print(f"\nFinished in {elapsed:.1f}s "
          f"({len(dataset)/elapsed:.0f} img/s)")

    with open(output_csv, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['image_id', 'pred_lat', 'pred_lon', 'pred_radius_km'])
        for img_id, la, lo, r in zip(ids, lats, lons, radii):
            w.writerow([img_id, f"{la:.6f}", f"{lo:.6f}", f"{r:.2f}"])

    print(f"\nWrote {len(ids)} rows to {output_csv}")
    print(f">> Ready to upload to Kaggle! <<")

    return ids, np.array(lats), np.array(lons), np.array(radii)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', default='models/dinov2_stage2.pth')
    p.add_argument('--test_dir',   default='test_images_sampled')
    p.add_argument('--output',     default='submission_dinov2.csv')
    p.add_argument('--batch_size', type=int, default=64)
    p.add_argument('--num_workers', type=int, default=4)
    p.add_argument('--no_tta', action='store_true')
    args = p.parse_args()

    run_inference(
        checkpoint  = args.checkpoint,
        test_dir    = args.test_dir,
        output_csv  = args.output,
        batch_size  = args.batch_size,
        num_workers = args.num_workers,
        tta         = not args.no_tta,
    )