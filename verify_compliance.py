"""
Check exactly what part of GeoCLIP we're using.
"""
from geoclip import GeoCLIP
import torch

print("Loading GeoCLIP...")
model = GeoCLIP()

print("\nComponents of GeoCLIP:")
print(f"  Image encoder: {type(model.image_encoder).__name__}")
print(f"  Location encoder: {type(model.location_encoder).__name__}")

print("\nInside image_encoder:")
print(f"  CLIP model: {type(model.image_encoder.CLIP).__name__}")
print(f"  MLP: {type(model.image_encoder.mlp).__name__}")

print("\n=== WHAT WE USED IN extract_geoclip_features.py ===")
print("We call: clip_model.get_image_features(...)")
print("This uses ONLY the CLIP ViT-L/14 backbone")
print("We do NOT pass through the geo-specific MLP")
print("We do NOT use the location encoder")
print("\nCONCLUSION: We're using pure OpenAI CLIP ViT-L/14")