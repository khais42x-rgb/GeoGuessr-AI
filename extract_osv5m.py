"""
extract_osv5m.py - Extract images from downloaded OSV5M zips
and match with GPS coordinates from train.csv.
"""
import os
import zipfile
import pandas as pd
from PIL import Image
import io


ZIPS_DIR   = 'external_data/zips'
CSV_PATH   = 'external_data/train.csv'
OUT_IMG_DIR = 'external_data/osv5m_images'
OUT_CSV    = 'external_data/osv5m_coords.csv'
MAX_IMAGES = 250000       # cap to avoid too much data
RESIZE_TO  = 384         # resize to save disk


def main():
    os.makedirs(OUT_IMG_DIR, exist_ok=True)

    # Load metadata
    print(f"Loading {CSV_PATH}...")
    df = pd.read_csv(CSV_PATH)
    print(f"  Total metadata rows: {len(df)}")
    print(f"  Columns: {df.columns.tolist()}")
    print(f"  Sample: {df.head(2).to_dict()}")

    # Build lookup dict: id → (lat, lon)
    # NOTE: adjust column names below if different!
    id_col = 'id' if 'id' in df.columns else df.columns[0]
    lat_col = 'latitude' if 'latitude' in df.columns else 'lat'
    lon_col = 'longitude' if 'longitude' in df.columns else 'lon'

    print(f"\nUsing columns: id={id_col}, lat={lat_col}, lon={lon_col}")

    id_to_coord = dict(zip(
        df[id_col].astype(str),
        zip(df[lat_col], df[lon_col])
    ))

    # Process zips
    zip_files = sorted([f for f in os.listdir(ZIPS_DIR) if f.endswith('.zip')])
    print(f"\nFound zips: {zip_files}")

    records = []
    processed = 0

    for zip_name in zip_files:
        if processed >= MAX_IMAGES:
            break

        zip_path = os.path.join(ZIPS_DIR, zip_name)
        print(f"\nProcessing {zip_name}...")

        with zipfile.ZipFile(zip_path, 'r') as z:
            image_files = [n for n in z.namelist() if n.lower().endswith(('.jpg', '.jpeg'))]
            print(f"  Contains {len(image_files)} images")

            for img_name in image_files:
                if processed >= MAX_IMAGES:
                    break

                # Extract image ID from filename (e.g., "000/000123456.jpg" → "000123456")
                image_id = os.path.splitext(os.path.basename(img_name))[0]

                if image_id not in id_to_coord:
                    continue

                lat, lon = id_to_coord[image_id]
                if not (-90 <= lat <= 90) or not (-180 <= lon <= 180):
                    continue

                # Extract and resize
                try:
                    with z.open(img_name) as f:
                        img = Image.open(io.BytesIO(f.read())).convert('RGB')
                        img.thumbnail((RESIZE_TO, RESIZE_TO), Image.LANCZOS)

                        out_id = f"ext_{processed:06d}"
                        img.save(os.path.join(OUT_IMG_DIR, f"{out_id}.jpg"),
                                'JPEG', quality=85)

                        records.append({
                            'image_id': out_id,
                            'latitude': float(lat),
                            'longitude': float(lon),
                        })
                        processed += 1

                        if processed % 500 == 0:
                            print(f"  {processed}/{MAX_IMAGES}")

                except Exception as e:
                    continue

    out_df = pd.DataFrame(records)
    out_df.to_csv(OUT_CSV, index=False)

    print(f"\n{'='*50}")
    print(f"Extracted: {len(records)} images")
    print(f"Images: {OUT_IMG_DIR}")
    print(f"CSV: {OUT_CSV}")


if __name__ == '__main__':
    main()