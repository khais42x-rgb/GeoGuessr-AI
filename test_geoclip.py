"""
test_geoclip.py - Zero-shot GeoCLIP eval (CPU version, works around library bugs)
"""
import os
import torch
import pandas as pd
import numpy as np
from geoclip import GeoCLIP

print("Loading GeoCLIP (CPU)...")
model = GeoCLIP()   # stays on CPU
model.eval()
print("Ready!")

df = pd.read_csv('noised_dataset/ground_truth_coordinates.csv')
val_df = df.tail(50).reset_index(drop=True)
print(f"\nTesting on {len(val_df)} validation images (slower on CPU)...")

def haversine(lat1, lon1, lat2, lon2):
    R = 6371.0
    lat1r, lat2r = np.radians(lat1), np.radians(lat2)
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat/2)**2 + np.cos(lat1r)*np.cos(lat2r)*np.sin(dlon/2)**2
    return 2 * R * np.arcsin(np.sqrt(np.clip(a, 0, 1)))

errors = []
for i, row in val_df.iterrows():
    img_path = f"noised_dataset/images/{row['image_id']}.jpg"
    if not os.path.exists(img_path):
        continue

    top_pred_gps, top_pred_prob = model.predict(img_path, top_k=1)
    pred_lat = float(top_pred_gps[0][0])
    pred_lon = float(top_pred_gps[0][1])

    err = haversine(pred_lat, pred_lon, row['latitude'], row['longitude'])
    errors.append(err)

    if (i + 1) % 5 == 0:
        print(f"  {i+1}/{len(val_df)}: median so far = {np.median(errors):.0f} km")

errors = np.array(errors)
print("\n" + "=" * 50)
print("GEOCLIP ZERO-SHOT RESULTS")
print("=" * 50)
print(f"Images tested:  {len(errors)}")
print(f"Median error:   {np.median(errors):.1f} km")
print(f"Mean error:     {np.mean(errors):.1f} km")
print(f"Within 25km:    {np.mean(errors < 25) * 100:.2f}%")
print(f"Within 200km:   {np.mean(errors < 200) * 100:.2f}%")
print(f"Within 750km:   {np.mean(errors < 750) * 100:.2f}%")
print(f"Within 2500km:  {np.mean(errors < 2500) * 100:.2f}%")
print(f"\nComparison:")
print(f"  v2 (ResNet50):        2244 km")
print(f"  DINOv2-Small:         1591 km")
print(f"  GeoCLIP zero-shot:    {np.median(errors):.0f} km")