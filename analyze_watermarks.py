"""
Analyze the bottom-right watermark of training images.
Check if there's a pattern with country.
"""
import os
import pandas as pd
import numpy as np
from PIL import Image
import reverse_geocoder as rg

CSV_PATH = 'noised_dataset/ground_truth_coordinates.csv'
IMG_DIR = 'noised_dataset/images'
N_SAMPLE = 500  # analyze a sample

df = pd.read_csv(CSV_PATH).sample(n=N_SAMPLE, random_state=42).reset_index(drop=True)
print(f"Analyzing {len(df)} random images...\n")

# Get countries for these
coords = [(row['latitude'], row['longitude']) for _, row in df.iterrows()]
country_results = rg.search(coords, mode=1)
countries = [r['cc'] for r in country_results]

# For each image, look at bottom-right corner
sizes = []
for i, row in df.head(30).iterrows():
    img_path = os.path.join(IMG_DIR, f"{row['image_id']}.jpg")
    if not os.path.exists(img_path):
        continue
    img = Image.open(img_path)
    sizes.append(img.size)

print(f"Image sizes (first 30): {set(sizes)}")
print("\nCountries in sample:")
from collections import Counter
c = Counter(countries)
for country, count in c.most_common(15):
    print(f"  {country}: {count}")