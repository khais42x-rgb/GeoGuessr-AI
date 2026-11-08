"""
Test which OpenCLIP models fit in your VRAM.
Start with smaller, work up.
"""
import torch
import open_clip

# Free the GPU first
torch.cuda.empty_cache()

# Show free memory
total_mb = torch.cuda.get_device_properties(0).total_memory / 1e6
print(f"Total GPU: {total_mb:.0f} MB")
print(f"Free GPU:  {(total_mb - torch.cuda.memory_allocated()/1e6):.0f} MB\n")

# Available models (from smallest to largest)
models_to_try = [
    ('ViT-B-16', 'laion2b_s34b_b88k'),           # ~150MB - safe baseline
    ('ViT-L-14', 'laion2b_s32b_b82k'),           # ~430MB - like current CLIP but bigger training
    ('ViT-H-14', 'laion2b_s32b_b79k'),           # ~1GB - big
    ('ViT-g-14', 'laion2b_s34b_b88k'),           # ~4GB - HUGE
    ('ViT-bigG-14', 'laion2b_s39b_b160k'),       # ~10GB - probably won't fit
]

for model_name, pretrained in models_to_try:
    print(f"\n{'='*50}")
    print(f"Trying: {model_name} / {pretrained}")
    try:
        model, _, preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained
        )
        model = model.cuda()
        model.eval()

        # Test forward pass
        dummy = torch.randn(1, 3, 224, 224).cuda()
        with torch.no_grad():
            feat = model.encode_image(dummy)

        used_mb = torch.cuda.memory_allocated() / 1e6
        n_params = sum(p.numel() for p in model.parameters()) / 1e6

        print(f"  ✅ SUCCESS")
        print(f"  Params: {n_params:.0f}M")
        print(f"  Feature dim: {feat.shape[-1]}")
        print(f"  GPU used: {used_mb:.0f} MB")

        del model, feat
        torch.cuda.empty_cache()

    except Exception as e:
        print(f"  ❌ FAILED: {str(e)[:200]}")
        torch.cuda.empty_cache() 