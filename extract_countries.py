"""
extract_countries.py - Get country codes for all training coordinates
Uses offline reverse_geocoder (fast, no internet needed).
"""
import numpy as np
import pandas as pd
import reverse_geocoder as rg
import time

CSV_PATH   = 'noised_dataset/ground_truth_coordinates.csv'
OUTPUT     = 'models/train_countries.npz'

print("Loading coordinates...")
df = pd.read_csv(CSV_PATH)
print(f"  {len(df)} coordinates")

print("\nReverse geocoding (fast, ~10 seconds)...")
t0 = time.time()
coords = [(lat, lon) for lat, lon in zip(df['latitude'], df['longitude'])]
results = rg.search(coords, mode=1)  # mode=1 uses single process, cleaner
print(f"  Done in {time.time()-t0:.1f}s")

# Extract country codes
country_codes = np.array([r['cc'] for r in results])
image_ids = df['image_id'].values
lats = df['latitude'].values
lons = df['longitude'].values

# Stats
unique_countries, counts = np.unique(country_codes, return_counts=True)
print(f"\nCountry statistics:")
print(f"  Total unique countries: {len(unique_countries)}")
print(f"  Top 10 by count:")
sorted_idx = np.argsort(-counts)
for idx in sorted_idx[:10]:
    print(f"    {unique_countries[idx]}: {counts[idx]:>5} images")

# Save
import os
os.makedirs('models', exist_ok=True)
np.savez(OUTPUT,
         image_ids=image_ids,
         countries=country_codes,
         lats=lats,
         lons=lons)

print(f"\nSaved to {OUTPUT}")