import shutil, os
os.makedirs('backup', exist_ok=True)

files_to_backup = [
    'submission_geoclip.csv',
    'submission_zeroshot_gpu_k3.csv',
    'submission_zeroshot_gpu_k10.csv',
    'submission_smart_ensemble_t500.csv',
    'submission_geoclip_finetuned.csv',
    'submission_dinov2.csv',
    'submission.csv',
    'models/geoclip_adapter.pth',
    'models/geoclip_train_features.npz',
    'models/dinov2_stage2.pth',
    'models/checkpoint_best.pth',
]

for f in files_to_backup:
    if os.path.exists(f):
        shutil.copy(f, f'backup/{os.path.basename(f)}')
        print(f'Backed up: {f}')
    else:
        print(f'Not found: {f}')

print('\nDone! Upload backup/ folder to Google Drive.')