import os
import numpy as np
import pandas as pd

# 1. Check for inputs
csv1_path = "submission_country_prior_v2_w0.7.csv"
csv2_path = "submission_country_prior_v2_w0.5.csv"

if not os.path.exists(csv1_path):
    raise FileNotFoundError(f"Missing {csv1_path}! Check file name.")
if not os.path.exists(csv2_path):
    # Fallback if w0.5 isn't found
    csv2_path = csv1_path

df1 = pd.read_csv(csv1_path)
df2 = pd.read_csv(csv2_path)

print(f"Loaded {csv1_path} ({len(df1)} rows)")
print(f"Loaded {csv2_path} ({len(df2)} rows)")

# 2. Convert Lat/Lon to 3D Unit Sphere Vectors
def latlon_to_xyz(la, lo):
    lar, lor = np.radians(la), np.radians(lo)
    x = np.cos(lar) * np.cos(lor)
    y = np.cos(lar) * np.sin(lor)
    z = np.sin(lar)
    return np.stack([x, y, z], axis=-1)

def xyz_to_latlon(xyz):
    norm = np.maximum(np.linalg.norm(xyz, axis=-1, keepdims=True), 1e-8)
    xyz_norm = xyz / norm
    x, y, z = xyz_norm[..., 0], xyz_norm[..., 1], xyz_norm[..., 2]
    lat = np.degrees(np.arcsin(np.clip(z, -1.0, 1.0)))
    lon = np.degrees(np.arctan2(y, x))
    return lat, lon

xyz1 = latlon_to_xyz(df1['pred_lat'].values, df1['pred_lon'].values)
xyz2 = latlon_to_xyz(df2['pred_lat'].values, df2['pred_lon'].values)

# 3. 75% Weight on Best Model (52.39), 25% Weight on Second Best (52.27)
xyz_blend = 0.75 * xyz1 + 0.25 * xyz2
lat_blend, lon_blend = xyz_to_latlon(xyz_blend)

# 4. Safe Weighted Average Radius
r_blend = np.clip(0.75 * df1['pred_radius_km'].values + 0.25 * df2['pred_radius_km'].values, 30.0, 5000.0)

df_out = pd.DataFrame({
    'image_id': df1['image_id'],
    'pred_lat': lat_blend,
    'pred_lon': lon_blend,
    'pred_radius_km': r_blend
})

output_file = "submission_pure_blend_w07_w05.csv"
df_out.to_csv(output_file, index=False)

print(f"\nSUCCESS! Generated {output_file}")
print("Head preview:")
print(df_out.head())