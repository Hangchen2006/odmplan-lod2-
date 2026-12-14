"""Extract approximate tree crowns from coloured points in surveyed planting areas."""
from dataclasses import dataclass


import numpy as np


@dataclass(frozen=True)
class Crown:
    x: float
    z: float
    height: float
    radius: float
    support: int


def estimate_crowns(points, colors, *, ground, spacing=5.0, min_points=18):
    """Inputs are metric Y-up points inside planting areas and 8-bit RGB values."""
    if spacing <= 0 or min_points < 1:
        raise ValueError("Expected positive spacing and support")
    p = np.asarray(points, dtype=float)
    rgb = np.asarray(colors, dtype=float)
    if p.ndim != 2 or p.shape[1] != 3 or rgb.shape != p.shape:
        raise ValueError("Expected corresponding Nx3 points and RGB")
    red, green, blue = rgb.T
    keep = ((green > red + 3) & (green > blue + 5) & (green > 22)
            & (p[:, 1] > ground + 2.5) & np.isfinite(p).all(axis=1))
    if keep.sum() < min_points:
        return []
    xy = p[keep][:, [0, 2]]
    h = p[keep, 1] - ground
    # Sparse grid prevents outliers from determining the size of a dense raster.
    cells, inverse = np.unique(np.floor(xy).astype(int), axis=0, return_inverse=True)
    heights = np.zeros(len(cells))
    np.maximum.at(heights, inverse.ravel(), h)
    centers = []
    result = []
    for i in np.argsort(-heights, kind="stable"):
        center = cells[i] + .5
        if centers and np.min(np.linalg.norm(np.asarray(centers)-center, axis=1)) < spacing:
            continue
        dist = np.linalg.norm(xy-center, axis=1)
        near = dist < spacing*.68
        if near.sum() < min_points or np.ptp(xy[near], axis=0).min() < 1:
            continue
        top = np.percentile(h[near], 93)
        if heights[i] > top + 3:
            continue
        radius = min(np.percentile(dist[near], 90), top*.42)
        centers.append(center)
        result.append(Crown(float(center[0]), float(center[1]), float(top),
                            float(radius), int(near.sum())))
    return result

