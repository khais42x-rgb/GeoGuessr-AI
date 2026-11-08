"""
check_progress.py - Live view of DINOv2 training progress
"""
import json
import os

# Try Stage 2 first, fall back to Stage 1
paths = [
    ('Stage 2', 'models/dinov2_stage2_history.json'),
    ('Stage 1', 'models/dinov2_stage1_history.json'),
]

for stage_name, path in paths:
    if os.path.exists(path):
        history = json.load(open(path))
        if len(history) == 0:
            continue

        print(f"\n{stage_name} Progress")
        print("=" * 62)
        print("Epoch | Median | Val Loss | Cell Acc | Gap    | Within 750km")
        print("-" * 62)

        for h in history:
            epoch  = h['epoch']
            median = h['median_km']
            vloss  = h['val_loss']
            vacc   = h['cell_acc']
            gap    = h['overfit_gap']
            w750   = h['within_750km']

            print(f" {epoch:3d}  | "
                  f"{median:6.0f} | "
                  f"{vloss:.4f}  | "
                  f"{vacc:5.2f}%  | "
                  f"{gap:+5.1f}  | "
                  f"{w750:5.2f}%")

        best_median = min(h['median_km'] for h in history)
        print(f"\nBest median so far: {best_median:.1f} km")