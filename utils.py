"""
utils.py - Helper functions (v2)

NEW: 3D spherical coordinate conversion.
     This is the key fix for the dateline problem.
"""

import math
import torch
import numpy as np

EARTH_RADIUS_KM = 6371.0


# ============================================================
# 3D SPHERE CONVERSIONS
# ============================================================
# WHY?  Latitude/longitude is a FLAT map of a ROUND world.
#       Longitude 179 and -179 are neighbours in reality
#       but opposite ends of the number line in math.
#
#       By converting to (x, y, z) on a unit sphere, we let
#       the neural network work in a space where "close in
#       numbers" always means "close on Earth".
# ============================================================

def latlon_to_xyz(lat, lon):
    """
    Convert lat/lon (degrees) to a 3D unit vector.

    Works with single numbers OR numpy arrays.

    Returns array of shape (..., 3)
    """
    lat_r = np.radians(np.asarray(lat, dtype=np.float64))
    lon_r = np.radians(np.asarray(lon, dtype=np.float64))

    x = np.cos(lat_r) * np.cos(lon_r)
    y = np.cos(lat_r) * np.sin(lon_r)
    z = np.sin(lat_r)

    return np.stack([x, y, z], axis=-1)


def xyz_to_latlon(xyz):
    """
    Convert a 3D unit vector back to lat/lon (degrees).

    Input shape: (..., 3)
    Returns: (lat, lon)
    """
    xyz = np.asarray(xyz, dtype=np.float64)

    # Make sure it is on the unit sphere
    norm = np.linalg.norm(xyz, axis=-1, keepdims=True)
    norm = np.clip(norm, 1e-8, None)
    xyz = xyz / norm

    x, y, z = xyz[..., 0], xyz[..., 1], xyz[..., 2]

    lat = np.degrees(np.arcsin(np.clip(z, -1.0, 1.0)))
    lon = np.degrees(np.arctan2(y, x))

    return lat, lon


def xyz_to_latlon_torch(xyz):
    """Same as above but for PyTorch tensors (used at inference)."""
    xyz = torch.nn.functional.normalize(xyz, dim=-1, eps=1e-8)

    x, y, z = xyz[..., 0], xyz[..., 1], xyz[..., 2]

    lat = torch.rad2deg(torch.asin(torch.clamp(z, -1.0, 1.0)))
    lon = torch.rad2deg(torch.atan2(y, x))

    return lat, lon


# ============================================================
# DISTANCE
# ============================================================

def haversine_np(lat1, lon1, lat2, lon2):
    """
    VECTORIZED great-circle distance in km.

    This replaces the slow Python for-loop from v1.
    It computes thousands of distances at once.
    """
    lat1 = np.radians(np.asarray(lat1, dtype=np.float64))
    lon1 = np.radians(np.asarray(lon1, dtype=np.float64))
    lat2 = np.radians(np.asarray(lat2, dtype=np.float64))
    lon2 = np.radians(np.asarray(lon2, dtype=np.float64))

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (np.sin(dlat / 2.0) ** 2 +
         np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2)
    a = np.clip(a, 0.0, 1.0)

    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def angular_error_km_torch(pred_xyz, true_xyz):
    """
    Distance in km between two batches of 3D unit vectors.
    Used inside the loss function.
    """
    pred = torch.nn.functional.normalize(pred_xyz, dim=-1, eps=1e-8)
    true = torch.nn.functional.normalize(true_xyz, dim=-1, eps=1e-8)

    cos_sim = torch.sum(pred * true, dim=-1)
    cos_sim = torch.clamp(cos_sim, -1.0 + 1e-7, 1.0 - 1e-7)

    return EARTH_RADIUS_KM * torch.acos(cos_sim)


# ============================================================
# MISC
# ============================================================

def get_device():
    if torch.cuda.is_available():
        device = torch.device('cuda')
        props = torch.cuda.get_device_properties(0)
        print(f"GPU:  {props.name}")
        print(f"VRAM: {props.total_memory / 1e9:.1f} GB")
        # Lets cuDNN pick the fastest algorithms for your GPU
        torch.backends.cudnn.benchmark = True
    else:
        device = torch.device('cpu')
        print("No GPU found - using CPU (will be slow)")
    return device


def count_parameters(model):
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters()
                    if p.requires_grad)
    print(f"Total parameters:     {total:,}")
    print(f"Trainable parameters: {trainable:,}")
    return trainable


class AverageMeter:
    """Tracks a running average."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / max(self.count, 1)

def summarize_errors(errors_km):
    """
    Turn an array of km errors into readable metrics.

    Args:
        errors_km: numpy array of distances in km

    Returns:
        Dictionary with median, mean, and % within thresholds
    """
    e = np.asarray(errors_km, dtype=np.float64)

    return {
        'median_km':     float(np.median(e)),
        'mean_km':       float(np.mean(e)),
        'within_25km':   float(np.mean(e < 25)   * 100),
        'within_200km':  float(np.mean(e < 200)  * 100),
        'within_750km':  float(np.mean(e < 750)  * 100),
        'within_2500km': float(np.mean(e < 2500) * 100),
    }