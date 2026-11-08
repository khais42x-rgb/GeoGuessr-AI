"""
build_cells.py - Divide the world into geographic cells
Run this ONCE before training.
"""

import os
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from utils import latlon_to_xyz, xyz_to_latlon


CSV_PATH = 'noised_dataset/ground_truth_coordinates.csv'
OUT_PATH = 'models/geo_cells.npy'
N_CELLS  = 75


def main():
    print("=" * 55)
    print("Building geographic cells")
    print("=" * 55)

    if not os.path.exists(CSV_PATH):
        print(f"ERROR: Cannot find {CSV_PATH}")
        print(f"Current folder: {os.getcwd()}")
        return

    df = pd.read_csv(CSV_PATH)
    print(f"Loaded {len(df)} coordinates from CSV")

    xyz = latlon_to_xyz(
        df['latitude'].values,
        df['longitude'].values
    )
    print(f"Converted to 3D sphere coordinates: {xyz.shape}")

    print(f"\nRunning k-means with {N_CELLS} clusters...")
    print("(this takes 30-60 seconds, please wait)")

    kmeans = KMeans(
        n_clusters=N_CELLS,
        n_init=10,
        random_state=42,
        verbose=0,
    )
    labels = kmeans.fit_predict(xyz)
    print("K-means complete!")

    centers = kmeans.cluster_centers_
    centers = centers / np.linalg.norm(centers, axis=1, keepdims=True)

    center_lat, center_lon = xyz_to_latlon(centers)
    cell_latlon = np.stack([center_lat, center_lon], axis=1)

    counts = np.bincount(labels, minlength=N_CELLS)
    print(f"\nCell statistics:")
    print(f"  Smallest cell: {counts.min()} images")
    print(f"  Largest cell:  {counts.max()} images")
    print(f"  Median cell:   {int(np.median(counts))} images")
    print(f"  Empty cells:   {int(np.sum(counts == 0))}")

    os.makedirs('models', exist_ok=True)
    np.save(OUT_PATH, cell_latlon)

    print(f"\nSaved {N_CELLS} cell centers to: {OUT_PATH}")
    print("=" * 55)
    print("DONE!")
    print("=" * 55)


if __name__ == '__main__':
    main()