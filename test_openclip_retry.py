"""
Retry the mid-size models with fp16 fallback.
"""
import torch
import open_clip
import time

torch.cuda.empty_cache()

total_mb = torch.cuda.get_device_properties(0).total_memory / 1e6
print(f"GPU: {total_mb:.0f} MB\n")

# Try mid-sized models
targets = [
    ('ViT-L-14', 'laion2b_s32b_b82k', 'FP32'),
    ('ViT-L-14', 'laion2b_s32b_b82k', 'FP16'),   # try fp16
    ('ViT-H-14', 'laion2b_s32b_b79k', 'FP16'),   # try in fp16
    ('ViT-g-14', 'laion2b_s34b_b88k', 'FP16'),
    ('ViT-bigG-14', 'laion2b_s39b_b160k', 'FP16'),
]

for model_name, pretrained, precision in targets:
    print(f"\n{'='*50}")
    print(f"Trying: {model_name} / {pretrained} / {precision}")
    print(f"{'='*50}")

    torch.cuda.empty_cache()

    try:
        t0 = time.time()
        model, _, preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained
        )
        print(f"  Downloaded/loaded in {time.time()-t0:.0f}s")

        if precision == 'FP16':
            model = model.half()   # convert to half precision

        model = model.cuda()
        model.eval()

        # Test with realistic batch
        dummy = torch.randn(4, 3, 224, 224).cuda()
        if precision == 'FP16':
            dummy = dummy.half()

        with torch.no_grad():
            feat = model.encode_image(dummy)

        used_mb = torch.cuda.memory_allocated() / 1e6
        n_params = sum(p.numel() for p in model.parameters()) / 1e6

        print(f"  ✅ SUCCESS")
        print(f"  Params: {n_params:.0f}M")
        print(f"  Feature dim: {feat.shape[-1]}")
        print(f"  GPU used (batch=4): {used_mb:.0f} MB")
        print(f"  Est. GPU for batch=16: ~{used_mb*4:.0f} MB")

        del model, feat, dummy

    except Exception as e:
        err_str = str(e)[:150]
        print(f"  ❌ FAILED: {err_str}")

    torch.cuda.empty_cache()