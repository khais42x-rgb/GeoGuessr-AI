import os

print('Combined training result:')
if os.path.exists('models/adapter_combined.pth'):
    import torch
    ckpt = torch.load('models/adapter_combined.pth', map_location='cpu', weights_only=False)
    print(f"  Exists, val median: {ckpt['best_median']:.1f} km")
    print(f"  Trained epoch: {ckpt.get('epoch', '?')}")
else:
    print('  Not found - did you run train_adapter_combined.py?')

print()
print('External features:')
if os.path.exists('models/openclip_external_features.npz'):
    print('  Exists')
else:
    print('  Not found')

print()
print('All model files:')
for f in sorted(os.listdir('models')):
    size_mb = os.path.getsize(os.path.join('models', f)) / 1e6
    print(f'  {f}  ({size_mb:.1f} MB)')