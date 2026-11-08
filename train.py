"""
train.py - DINOv2 two-stage training

Stage 1 (linear probing):
    - Freeze DINOv2, train only the head
    - Fast (~30 min), safe baseline
    - Saves to models/dinov2_stage1.pth

Stage 2 (fine-tuning):
    - Load Stage 1 weights
    - Unfreeze last 4 transformer blocks
    - Slow (~90 min), refines features
    - Saves to models/dinov2_stage2.pth (this is your main submission)
"""

import os
import json
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.amp import autocast, GradScaler

from model import (GeoModel, GeoLoss, build_optimizer,
                   decode_predictions)
from dataset import create_data_loaders
from utils import (get_device, count_parameters, AverageMeter,
                   latlon_to_xyz, xyz_to_latlon_torch,
                   haversine_np, summarize_errors)


CONFIG = {
    'csv_path':   'noised_dataset/ground_truth_coordinates.csv',
    'image_dir':  'noised_dataset/images',
    'cells_path': 'models/geo_cells.npy',
    'save_dir':   'models',

    'backbone':   'dinov2_vits14',
    'dropout':    0.3,
    'img_size':   224,

    'batch_size':  48,          # DINOv2-S fits comfortably
    'num_workers': 4,

    # Stage 1: linear probing (backbone frozen)
    'stage1_epochs':  15,
    'stage1_head_lr': 1e-3,

    # Stage 2: fine-tuning (last blocks unfrozen)
    'stage2_epochs':      20,
    'stage2_backbone_lr': 1e-5,     # very small for backbone
    'stage2_head_lr':     3e-4,     # smaller than stage 1
    'stage2_unfreeze':    4,        # last 4 blocks

    'weight_decay': 5e-4,

    'w_cell': 1.0,
    'w_xyz':  0.5,
    'w_conf': 0.2,

    'mixup_alpha': 0.4,
    'mixup_prob':  0.5,

    'top_k':       10,
    'alpha':       0.75,
    'temperature': 1.0,

    'patience': 5,
}


def mixup_batch(images, cells, xyz, n_cells, alpha=0.4):
    batch_size = images.size(0)
    lam = np.random.beta(alpha, alpha)
    lam = max(lam, 1 - lam)

    perm = torch.randperm(batch_size, device=images.device)

    mixed_images = lam * images + (1 - lam) * images[perm]

    cell_onehot = F.one_hot(cells, n_cells).float()
    mixed_cells = lam * cell_onehot + (1 - lam) * cell_onehot[perm]

    mixed_xyz = lam * xyz + (1 - lam) * xyz[perm]
    mixed_xyz = F.normalize(mixed_xyz, dim=-1, eps=1e-8)

    return mixed_images, mixed_cells, mixed_xyz


def train_one_epoch(model, loader, criterion, optimizer,
                    scheduler, scaler, device, n_cells, cfg):
    model.train()

    meters = {k: AverageMeter() for k in ['total', 'cell', 'xyz', 'conf']}
    correct, seen = 0, 0
    t0 = time.time()

    for i, (images, xyz, cell, _latlon) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        xyz    = xyz.to(device, non_blocking=True)
        cell   = cell.to(device, non_blocking=True)

        use_mixup = (cfg['mixup_alpha'] > 0 and
                     np.random.rand() < cfg['mixup_prob'])
        if use_mixup:
            images_in, cell_in, xyz_in = mixup_batch(
                images, cell, xyz, n_cells, cfg['mixup_alpha']
            )
        else:
            images_in, cell_in, xyz_in = images, cell, xyz

        optimizer.zero_grad(set_to_none=True)

        with autocast('cuda', enabled=(device.type == 'cuda')):
            cell_logits, pred_xyz, log_r = model(images_in)
            loss, parts = criterion(
                cell_logits, pred_xyz, log_r, cell_in, xyz_in
            )

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        bs = images.size(0)
        for k in meters:
            meters[k].update(parts[k], bs)

        with torch.no_grad():
            if not use_mixup:
                correct += (cell_logits.argmax(1) == cell).sum().item()
                seen    += bs

        if (i + 1) % 100 == 0:
            pct = (i + 1) / len(loader) * 100
            acc_str = (f"{correct/seen*100:5.2f}%" if seen > 0
                       else "  --  ")
            print(f"  [{pct:5.1f}%] "
                  f"loss {meters['total'].avg:.4f} | "
                  f"cell {meters['cell'].avg:.4f} | "
                  f"acc {acc_str} | "
                  f"{time.time()-t0:.0f}s")

    return {
        'train_loss':     meters['total'].avg,
        'train_cell':     meters['cell'].avg,
        'train_xyz':      meters['xyz'].avg,
        'train_cell_acc': correct / max(seen, 1) * 100,
    }


@torch.no_grad()
def validate(model, loader, criterion, device,
             cell_centers_xyz, top_k, alpha, temperature):
    model.eval()

    loss_meter = AverageMeter()
    correct, seen = 0, 0

    all_pred_lat, all_pred_lon = [], []
    all_true_lat, all_true_lon = [], []
    all_radius = []

    for images, xyz, cell, latlon in loader:
        images = images.to(device, non_blocking=True)
        xyz    = xyz.to(device, non_blocking=True)
        cell   = cell.to(device, non_blocking=True)

        with autocast('cuda', enabled=(device.type == 'cuda')):
            cell_logits, pred_xyz, log_r = model(images)
            loss, _ = criterion(cell_logits, pred_xyz, log_r, cell, xyz)

        loss_meter.update(loss.item(), images.size(0))
        correct += (cell_logits.argmax(1) == cell).sum().item()
        seen    += images.size(0)

        final_xyz, radius = decode_predictions(
            cell_logits.float(), pred_xyz.float(), log_r.float(),
            cell_centers_xyz, top_k=top_k, alpha=alpha,
            temperature=temperature,
        )

        plat, plon = xyz_to_latlon_torch(final_xyz)

        all_pred_lat.append(plat.cpu().numpy())
        all_pred_lon.append(plon.cpu().numpy())
        all_true_lat.append(latlon[:, 0].numpy())
        all_true_lon.append(latlon[:, 1].numpy())
        all_radius.append(radius.cpu().numpy())

    pred_lat = np.concatenate(all_pred_lat)
    pred_lon = np.concatenate(all_pred_lon)
    true_lat = np.concatenate(all_true_lat)
    true_lon = np.concatenate(all_true_lon)
    radii    = np.concatenate(all_radius)

    errors = haversine_np(pred_lat, pred_lon, true_lat, true_lon)

    results = summarize_errors(errors)
    results['val_loss'] = loss_meter.avg
    results['cell_acc'] = correct / max(seen, 1) * 100

    return results, errors, radii


def calibrate_radius(errors_km, radii_km, coverage=0.68):
    ratio = errors_km / np.clip(radii_km, 1e-6, None)
    return max(float(np.percentile(ratio, coverage * 100)), 1e-3)


def run_stage(model, train_loader, val_loader, criterion,
              cell_xyz_t, device, n_cells, cfg,
              stage_name, epochs, backbone_lr, head_lr,
              save_path, log_path):
    """Run one training stage with early stopping."""

    print("\n" + "=" * 58)
    print(f"STAGE: {stage_name}")
    print(f"Epochs: {epochs} | backbone_lr: {backbone_lr} | "
          f"head_lr: {head_lr}")
    print("=" * 58)

    optimizer, max_lrs = build_optimizer(
        model,
        backbone_lr = backbone_lr,
        head_lr     = head_lr,
        weight_decay= cfg['weight_decay'],
    )

    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr          = max_lrs,
        epochs          = epochs,
        steps_per_epoch = len(train_loader),
        pct_start       = 0.10,
        div_factor      = 10.0,
        final_div_factor= 100.0,
    )

    scaler = GradScaler('cuda', enabled=(device.type == 'cuda'))

    best_median = float('inf')
    bad_epochs  = 0
    history     = []

    for epoch in range(1, epochs + 1):
        print(f"\n[{stage_name}] EPOCH {epoch}/{epochs}")
        print("-" * 44)

        tr = train_one_epoch(
            model, train_loader, criterion, optimizer,
            scheduler, scaler, device, n_cells, cfg
        )

        val, errors, radii = validate(
            model, val_loader, criterion, device,
            cell_xyz_t, cfg['top_k'], cfg['alpha'], cfg['temperature']
        )

        gap = tr['train_cell_acc'] - val['cell_acc']

        print(f"\n  train loss {tr['train_loss']:.4f}   "
              f"cell acc {tr['train_cell_acc']:5.2f}%")
        print(f"  val   loss {val['val_loss']:.4f}   "
              f"cell acc {val['cell_acc']:5.2f}%")
        print(f"  overfit gap {gap:+5.1f} pp")
        print(f"  MEDIAN ERROR {val['median_km']:8.1f} km")
        print(f"  within  200 km  {val['within_200km']:5.2f}%")
        print(f"  within  750 km  {val['within_750km']:5.2f}%")
        print(f"  within 2500 km  {val['within_2500km']:5.2f}%")

        history.append({'epoch': epoch, 'stage': stage_name,
                        'overfit_gap': gap, **tr, **val})
        with open(log_path, 'w') as f:
            json.dump(history, f, indent=2)

        if val['median_km'] < best_median - 1.0:
            improvement = best_median - val['median_km']
            best_median = val['median_km']
            bad_epochs  = 0

            radius_scale = calibrate_radius(errors, radii)

            torch.save({
                'epoch':            epoch,
                'stage':            stage_name,
                'model_state_dict': model.state_dict(),
                'backbone':         cfg['backbone'],
                'n_cells':          n_cells,
                'cell_latlon':      np.load(cfg['cells_path']),
                'dropout':          cfg['dropout'],
                'img_size':         cfg['img_size'],
                'top_k':            cfg['top_k'],
                'alpha':            cfg['alpha'],
                'temperature':      cfg['temperature'],
                'radius_scale':     radius_scale,
                'val_results':      val,
            }, save_path)

            print(f"  >> NEW BEST (improved {improvement:.1f} km)")
        else:
            bad_epochs += 1
            print(f"  no improvement ({bad_epochs}/{cfg['patience']})")
            if bad_epochs >= cfg['patience']:
                print("  Early stopping.")
                break

    print(f"\n{stage_name} done. Best median: {best_median:.1f} km")
    return best_median


def main():
    print("=" * 58)
    print("GeoGuessr AI - DINOv2 Two-Stage Training")
    print("=" * 58)

    device = get_device()

    if not os.path.exists(CONFIG['cells_path']):
        raise FileNotFoundError(
            f"Cell file not found: {CONFIG['cells_path']}\n"
            f"Run: python build_cells.py"
        )

    cell_latlon = np.load(CONFIG['cells_path'])
    n_cells     = len(cell_latlon)
    print(f"Loaded {n_cells} geographic cells")

    cell_xyz_np = latlon_to_xyz(
        cell_latlon[:, 0], cell_latlon[:, 1]
    ).astype(np.float32)
    cell_xyz_t = torch.from_numpy(cell_xyz_np).to(device)

    train_loader, val_loader = create_data_loaders(
        csv_path         = CONFIG['csv_path'],
        image_dir        = CONFIG['image_dir'],
        cell_centers_xyz = cell_xyz_np,
        batch_size       = CONFIG['batch_size'],
        num_workers      = CONFIG['num_workers'],
        img_size         = CONFIG['img_size'],
        use_weighted_sampler = True,
    )

    print()
    model = GeoModel(
        n_cells    = n_cells,
        backbone   = CONFIG['backbone'],
        pretrained = True,
        dropout    = CONFIG['dropout'],
    ).to(device)

    criterion = GeoLoss(
        w_cell = CONFIG['w_cell'],
        w_xyz  = CONFIG['w_xyz'],
        w_conf = CONFIG['w_conf'],
    ).to(device)

    os.makedirs(CONFIG['save_dir'], exist_ok=True)

    # =========================================================
    # STAGE 1: Linear probing
    # =========================================================
    model.freeze_backbone()
    print("\nTrainable params for Stage 1:")
    count_parameters(model)

    stage1_best = run_stage(
        model, train_loader, val_loader, criterion,
        cell_xyz_t, device, n_cells, CONFIG,
        stage_name  = 'STAGE1',
        epochs      = CONFIG['stage1_epochs'],
        backbone_lr = 0.0,
        head_lr     = CONFIG['stage1_head_lr'],
        save_path   = f"{CONFIG['save_dir']}/dinov2_stage1.pth",
        log_path    = f"{CONFIG['save_dir']}/dinov2_stage1_history.json",
    )

    # =========================================================
    # STAGE 2: Fine-tuning (unfreeze last blocks)
    # =========================================================
    print("\n" + "=" * 58)
    print("Loading best Stage 1 model for Stage 2...")
    ckpt = torch.load(f"{CONFIG['save_dir']}/dinov2_stage1.pth",
                      map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    print("Loaded.")

    model.unfreeze_backbone(last_n_blocks=CONFIG['stage2_unfreeze'])
    print("\nTrainable params for Stage 2:")
    count_parameters(model)

    stage2_best = run_stage(
        model, train_loader, val_loader, criterion,
        cell_xyz_t, device, n_cells, CONFIG,
        stage_name  = 'STAGE2',
        epochs      = CONFIG['stage2_epochs'],
        backbone_lr = CONFIG['stage2_backbone_lr'],
        head_lr     = CONFIG['stage2_head_lr'],
        save_path   = f"{CONFIG['save_dir']}/dinov2_stage2.pth",
        log_path    = f"{CONFIG['save_dir']}/dinov2_stage2_history.json",
    )

    # =========================================================
    # SUMMARY
    # =========================================================
    print("\n" + "=" * 58)
    print("TRAINING COMPLETE")
    print("=" * 58)
    print(f"  Stage 1 best median: {stage1_best:.1f} km")
    print(f"  Stage 2 best median: {stage2_best:.1f} km")
    print()
    print(f"  Submit using:")
    print(f"    python inference.py --checkpoint "
          f"models/dinov2_stage2.pth --output submission_dinov2.csv")
    print("=" * 58)


if __name__ == '__main__':
    main()