"""
Retest with quick_gelu=True to match OpenAI's original.
"""
import os
import torch
import numpy as np
from PIL import Image
from geoclip import GeoCLIP
import open_clip


device = torch.device('cuda')

print("Loading via GeoCLIP...")
geoclip_model = GeoCLIP()
geoclip_processor = geoclip_model.image_encoder.image_processor
geoclip_clip = geoclip_model.image_encoder.CLIP.to(device).eval()

print("Loading pure OpenAI CLIP with quick_gelu=True...")
pure_model, _, pure_preprocess = open_clip.create_model_and_transforms(
    'ViT-L-14-quickgelu', pretrained='openai'   # note the -quickgelu suffix!
)
pure_model = pure_model.to(device).eval()

test_files = sorted(os.listdir('test_images_sampled'))[:5]

print("\nComparing:")
for fname in test_files:
    img = Image.open(f'test_images_sampled/{fname}').convert('RGB')

    pv1 = geoclip_processor(images=img, return_tensors="pt")["pixel_values"].to(device)
    with torch.no_grad():
        out1 = geoclip_clip.get_image_features(pixel_values=pv1)
        f1 = out1.image_embeds if hasattr(out1, 'image_embeds') else (
            out1.pooler_output if hasattr(out1, 'pooler_output') else out1)
    f1 = f1.cpu().numpy().flatten()

    pv2 = pure_preprocess(img).unsqueeze(0).to(device)
    with torch.no_grad():
        f2 = pure_model.encode_image(pv2).cpu().numpy().flatten()

    cosine = np.dot(f1, f2) / (np.linalg.norm(f1) * np.linalg.norm(f2))
    l2 = np.linalg.norm(f1 - f2)
    print(f"  {fname}: cosine={cosine:.6f}, L2={l2:.4f}")