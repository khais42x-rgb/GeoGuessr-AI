"""
ocr_train.py - OCR watermarks on training images.
Build contributor → country lookup table.
"""
import os
import time
import pandas as pd
import numpy as np
from PIL import Image
import pytesseract
from collections import defaultdict, Counter
import reverse_geocoder as rg
import re

# CHANGE THIS PATH IF NEEDED
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

CSV_PATH   = 'noised_dataset/ground_truth_coordinates.csv'
IMG_DIR    = 'noised_dataset/images'
OUTPUT     = 'models/contributor_country_map.json'
BATCH_LOG  = 500


def clean_ocr_text(text):
    """Clean OCR output to extract contributor name."""
    text = text.replace('\n', ' ').strip()
    # Remove © symbols and common OCR noise
    text = text.replace('©', '').replace('«', '').strip()
    # Remove leading "Google" or "Google Maps"
    text = re.sub(r'^[Gg]oogle\s*(Maps)?', '', text).strip()
    # Truncate to first 40 chars (attribution should be short)
    return text[:40].strip()


def main():
    print("Loading training data...")
    df = pd.read_csv(CSV_PATH)
    print(f"  Total: {len(df)} images")

    print("Getting countries for coords...")
    coords = list(zip(df['latitude'].values, df['longitude'].values))
    results = rg.search(coords, mode=1)
    countries = [r['cc'] for r in results]

    # Map image_id → country
    id_to_country = dict(zip(df['image_id'].values, countries))

    contributor_to_country = defaultdict(list)
    n_google = 0
    n_named = 0
    n_empty = 0
    n_failed = 0

    print(f"\nOCR-ing {len(df)} images...")
    t0 = time.time()

    for i, image_id in enumerate(df['image_id'].values):
        img_path = os.path.join(IMG_DIR, f"{image_id}.jpg")
        if not os.path.exists(img_path):
            n_failed += 1
            continue

        try:
            img = Image.open(img_path).convert('RGB')
            w, h = img.size

            # Bottom right — attribution area
            crop = img.crop((w-350, h-35, w, h))
            # Upscale 3x for better OCR
            crop = crop.resize((crop.size[0]*3, crop.size[1]*3), Image.LANCZOS)

            # Convert to grayscale for cleaner OCR
            crop = crop.convert('L')

            text = pytesseract.image_to_string(crop, config='--psm 7 -l eng').strip()
            text_clean = clean_ocr_text(text)

            if not text_clean:
                n_empty += 1
                continue

            country = id_to_country.get(image_id, 'XX')

            if 'oogl' in text_clean.lower() or text_clean.lower().startswith('g'):
                contributor_to_country['GOOGLE'].append(country)
                n_google += 1
            else:
                contributor_to_country[text_clean].append(country)
                n_named += 1

        except Exception:
            n_failed += 1

        if (i + 1) % BATCH_LOG == 0:
            elapsed = time.time() - t0
            eta = elapsed / (i + 1) * (len(df) - i - 1)
            print(f"  {i+1}/{len(df)} | elapsed {elapsed:.0f}s | eta {eta:.0f}s")

    print(f"\n{'='*60}")
    print(f"OCR done in {time.time()-t0:.0f}s")
    print(f"  Google:  {n_google}")
    print(f"  Named:   {n_named}")
    print(f"  Empty:   {n_empty}")
    print(f"  Failed:  {n_failed}")

    # Build contributor -> (dominant_country, confidence)
    contributor_map = {}
    for contributor, ctry_list in contributor_to_country.items():
        counts = Counter(ctry_list)
        total = len(ctry_list)
        top_country, top_count = counts.most_common(1)[0]
        confidence = top_count / total

        # Only keep useful mappings
        if total >= 3:  # need at least 3 samples
            contributor_map[contributor] = {
                'country': top_country,
                'confidence': confidence,
                'count': total,
                'top3': dict(counts.most_common(3)),
            }

    # Show top contributors
    print(f"\n{'='*60}")
    print(f"Top contributors ({len(contributor_map)} with >=3 samples):\n")
    sorted_c = sorted(contributor_map.items(), key=lambda x: -x[1]['count'])[:20]
    for contributor, info in sorted_c:
        print(f"  '{contributor}' ({info['count']} imgs, "
              f"{info['confidence']*100:.0f}% {info['country']}): {info['top3']}")

    # Save
    import json
    os.makedirs('models', exist_ok=True)
    with open(OUTPUT, 'w') as f:
        json.dump(contributor_map, f, indent=2)

    print(f"\nSaved to {OUTPUT}")
    print(f"Total mappings: {len(contributor_map)}")


if __name__ == '__main__':
    main()