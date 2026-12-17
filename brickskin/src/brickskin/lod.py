"""Level of detail: quadric decimation of the whole skin (parts are carved from the decimated skin, so their seams stay planar)."""
from __future__ import annotations

import numpy as np
import trimesh

from .smooth import is_manifold


def decimate(mesh: trimesh.Trimesh, target_faces: int) -> trimesh.Trimesh:
    """Quadric edge-collapse decimation to about `target_faces`; falls back to the input if the result would be invalid."""
    if len(mesh.faces) <= target_faces:
        return mesh
    out = mesh.simplify_quadric_decimation(face_count=target_faces)
    out = trimesh.Trimesh(out.vertices, out.faces, process=True)
    if out.is_watertight and is_manifold(out) and out.volume > 0:
        return out
    return mesh


def deviation(coarse: trimesh.Trimesh, fine: trimesh.Trimesh, n: int = 4000, seed: int = 0) -> dict:
    """Distance (voxel units) from points sampled on `coarse` to `fine` and back: mean and max (a symmetric Hausdorff estimate)."""
    out = {}
    for tag, a, b in (('coarse_to_fine', coarse, fine), ('fine_to_coarse', fine, coarse)):
        pts, _ = trimesh.sample.sample_surface(a, n, seed=seed)
        _, dist, _ = trimesh.proximity.closest_point(b, pts)
        out[tag + '_mean'], out[tag + '_max'] = float(dist.mean()), float(dist.max())
    out['hausdorff'] = max(out['coarse_to_fine_max'], out['fine_to_coarse_max'])
    return out
