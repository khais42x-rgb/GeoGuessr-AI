"""
Extract and analyze watermarks from training images.
Uses OCR on the bottom-right corner.
"""
import os
import pandas as pd
import numpy as np
from PIL import Image
import reverse_geocoder as rg
from collections import Counter, defaultdict

# First check if pytesseract available
try:
    import pytesseract
    HAS_OCR = True
except ImportError:
    HAS_OCR = False
    print("pytesseract not available - install with: pip install pytesseract")
    print("Also need Tesseract binary: https://github.com/UB-Mannheim/tesseract/wiki")

CSV_PATH = 'noised_dataset/ground_truth_coordinates.csv'
IMG_DIR = 'noised_dataset/images'
N_SAMPLE = 200  # more samples

df = pd.read_csv(CSV_PATH).sample(n=N_SAMPLE, random_state=42).reset_index(drop=True)
print(f"\nAnalyzing {len(df)} random images...\n")

coords = [(row['latitude'], row['longitude']) for _, row in df.iterrows()]
country_results = rg.search(coords, mode=1)
countries = [r['cc'] for r in country_results]

# Method 1: Simple visual analysis (no OCR)
# The watermark logo takes specific pixel area
# Let's just extract a small crop and hash it

print("="*60)
print("METHOD 1: Simple watermark region hash")
print("="*60)

# Hash the bottom-right 200x50 corner to find unique attributions
from hashlib import md5

hash_to_country = defaultdict(list)
hash_to_images = defaultdict(int)

for i, row in df.iterrows():
    img_path = os.path.join(IMG_DIR, f"{row['image_id']}.jpg")
    if not os.path.exists(img_path):
        continue
    
    try:
        img = Image.open(img_path).convert('RGB')
        # Bottom right 300x40 corner
        w, h = img.size
        crop = img.crop((w-300, h-40, w, h))
        # Get the pixel array, downsample for robust hashing
        arr = np.array(crop.resize((60, 8)))
        # Hash mean color per column (rough watermark signature)
        signature = md5(arr.tobytes()).hexdigest()[:8]
        
        hash_to_country[signature].append(countries[i])
        hash_to_images[signature] += 1
    except Exception as e:
        continue

# Show most common watermarks and their country distribution
print(f"\nUnique watermark signatures: {len(hash_to_country)}")
print(f"Most common (top 10):")
sorted_hashes = sorted(hash_to_country.items(), key=lambda x: -len(x[1]))
for sig, ctry_list in sorted_hashes[:10]:
    ctry_count = Counter(ctry_list)
    top3 = ctry_count.most_common(3)
    print(f"  {sig}: {len(ctry_list):3d} images | top: {top3}")


# Method 2: Try OCR if available
if HAS_OCR:
    print("\n" + "="*60)
    print("METHOD 2: OCR on watermarks")
    print("="*60)
    
    ocr_to_country = defaultdict(list)
    
    for i, row in df.head(50).iterrows():
        img_path = os.path.join(IMG_DIR, f"{row['image_id']}.jpg")
        if not os.path.exists(img_path):
            continue
        
        try:
            img = Image.open(img_path).convert('RGB')
            w, h = img.size
            crop = img.crop((w-350, h-40, w, h))
            # Upscale for better OCR
            crop = crop.resize((crop.size[0]*3, crop.size[1]*3))
            text = pytesseract.image_to_string(crop).strip()
            if text:
                # Clean text
                text_clean = text.replace('\n', ' ').replace('©', '').strip()
                # Extract meaningful part (contributor name)
                ocr_to_country[text_clean[:30]].append(countries[i])
        except Exception as e:
            continue
    
    print(f"\nOCR results (top 15):")
    sorted_ocr = sorted(ocr_to_country.items(), key=lambda x: -len(x[1]))
    for text, ctry_list in sorted_ocr[:15]:
        ctry_count = Counter(ctry_list)
        top3 = ctry_count.most_common(3)
        print(f"  '{text}': {len(ctry_list)} imgs | {top3}")