"""
download_external.py - Download subset of OSV5M for training augmentation.
Downloads ~20k geo-tagged street view images.
"""
import os
import time
import io
import numpy as np
import pandas as pd
from PIL import Image
from datasets import load_dataset


OUTPUT_DIR = 'external_data/osv5m_subset'
OUTPUT_CSV = 'external_data/osv5m_coords.csv'
N_IMAGES = 20000
BATCH_LOG = 500


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs('external_data', exist_ok=True)

    print(f"Loading OSV5M dataset (streaming mode)...")
    print("This may take a minute to connect...")
    
    # Load in streaming mode to avoid downloading everything
    ds = load_dataset(
        "osv5m/osv5m",
        split="train",
        streaming=True,
        trust_remote_code=True,
    )

    print(f"\nDownloading {N_IMAGES} images...")
    
    records = []
    saved = 0
    skipped = 0
    t0 = time.time()

    for i, sample in enumerate(ds):
        if saved >= N_IMAGES:
            break

        try:
            img = sample['image']  # PIL Image already
            lat = float(sample['latitude'])
            lon = float(sample['longitude'])
            
            # Skip invalid coords
            if not (-90 <= lat <= 90) or not (-180 <= lon <= 180):
                skipped += 1
                continue

            # Save with unique ID
            image_id = f"ext_{saved:06d}"
            img_path = os.path.join(OUTPUT_DIR, f"{image_id}.jpg")
            
            # Convert to RGB if needed
            if img.mode != 'RGB':
                img = img.convert('RGB')
            
            # Resize to reasonable size (saves disk space)
            img.thumbnail((512, 512), Image.LANCZOS)
            img.save(img_path, 'JPEG', quality=85)
            
            records.append({
                'image_id': image_id,
                'latitude': lat,
                'longitude': lon,
            })
            saved += 1

            if saved % BATCH_LOG == 0:
                elapsed = time.time() - t0
                rate = saved / elapsed
                eta = (N_IMAGES - saved) / rate
                print(f"  {saved}/{N_IMAGES} | {elapsed:.0f}s | {rate:.1f} img/s | eta {eta:.0f}s")

        except Exception as e:
            skipped += 1
            if skipped % 100 == 0:
                print(f"  Skipped: {skipped}")

    # Save CSV
    df = pd.DataFrame(records)
    df.to_csv(OUTPUT_CSV, index=False)

    print(f"\n{'='*50}")
    print(f"Downloaded: {saved}")
    print(f"Skipped: {skipped}")
    print(f"CSV saved: {OUTPUT_CSV}")
    print(f"Images: {OUTPUT_DIR}")
    print(f"Time: {(time.time()-t0)/60:.1f} min")


if __name__ == '__main__':
    main()