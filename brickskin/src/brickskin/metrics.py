"""Quality metrics for skins (E1): proxy fidelity, thin-feature survival, mass properties, stair-step residue.

All meshes are in index units (voxel (i, j, k) spans [i, i+1] x [j, j+1] x [k, k+1]) and z is not rescaled.
"""
from __future__ import annotations

import numpy as np
import trimesh
from scipy import ndimage as ndi

_JITTER = 1e-5  # keeps column rays off the axis-aligned edges of blocky baseline meshes


def solid_at_voxel_centers(mesh: trimesh.Trimesh, shape: tuple[int, int, int] = (20, 20, 20)) -> np.ndarray:
    """Boolean grid: is each voxel centre inside the closed mesh? Ray parity along z, one ray per (x, y) column."""
    inside = np.zeros(shape, dtype=bool)
    if not len(mesh.faces):
        return inside
    tri = mesh.triangles  # (F, 3, 3)
    cx, cy = np.meshgrid(np.arange(shape[0]) + 0.5 + _JITTER, np.arange(shape[1]) + 0.5 + 1.3 * _JITTER, indexing='ij')
    cols = np.stack([cx.ravel(), cy.ravel()], axis=1)  # (Q, 2)
    hits_col, hits_z = [], []
    for start in range(0, len(tri), 4000):
        t = tri[start:start + 4000]
        a, b, c = t[:, 0, :2], t[:, 1, :2], t[:, 2, :2]
        den = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
        ok = np.abs(den) > 1e-12
        px, py = cols[None, :, 0] - c[:, None, 0], cols[None, :, 1] - c[:, None, 1]
        with np.errstate(all='ignore'):  # degenerate (edge-on) triangles divide by ~0; they are masked out by `ok`
            u = ((b[:, None, 1] - c[:, None, 1]) * px + (c[:, None, 0] - b[:, None, 0]) * py) / den[:, None]
            v = ((c[:, None, 1] - a[:, None, 1]) * px + (a[:, None, 0] - c[:, None, 0]) * py) / den[:, None]
            w = 1.0 - u - v
            hit = ok[:, None] & (u >= 0) & (v >= 0) & (w >= 0)
        ti, qi = np.nonzero(hit)
        z = u[ti, qi] * t[ti, 0, 2] + v[ti, qi] * t[ti, 1, 2] + w[ti, qi] * t[ti, 2, 2]
        hits_col.append(qi)
        hits_z.append(z)
    qi, z = np.concatenate(hits_col), np.concatenate(hits_z)
    order = np.argsort(qi, kind='stable')
    qi, z = qi[order], z[order]
    bounds = np.searchsorted(qi, np.arange(len(cols) + 1))
    centres = np.arange(shape[2]) + 0.5
    flat = inside.reshape(-1, shape[2])
    for q in range(len(cols)):
        zs = np.sort(z[bounds[q]:bounds[q + 1]])
        if len(zs):
            flat[q] = np.searchsorted(zs, centres) % 2 == 1
    return inside


def run_lengths(occ: np.ndarray) -> np.ndarray:
    """Per voxel: length of the occupied run through it along x, y, z -> [3, X, Y, Z] (0 where empty)."""
    out = np.zeros((3,) + occ.shape, dtype=np.int16)
    for axis in range(3):
        structure = np.zeros((3, 3, 3), dtype=bool)
        idx = [1, 1, 1]
        for d in (0, 1, 2):
            idx[axis] = d
            structure[tuple(idx)] = True
        labels, _ = ndi.label(occ, structure=structure)
        counts = np.bincount(labels.ravel())
        counts[0] = 0
        out[axis] = counts[labels]
    return out


def thin_voxels(occ: np.ndarray) -> np.ndarray:
    """Occupied voxels that are exactly one voxel thick along at least one axis (what naive smoothing erodes)."""
    return ((run_lengths(occ) == 1) & occ).any(axis=0)


def proxy_metrics(mesh: trimesh.Trimesh, occ: np.ndarray) -> dict:
    """Fidelity of the mesh solid to the brick occupancy, sampled at voxel centres (invariant I1)."""
    if not len(mesh.faces):
        return {'iou': 0.0, 'miss_rate': 1.0, 'spill_rate': 0.0, 'thin_survival': 0.0, 'vanished': True}
    inside = solid_at_voxel_centers(mesh, occ.shape)
    thin = thin_voxels(occ)
    return {
        'iou': float((inside & occ).sum() / max((inside | occ).sum(), 1)),
        'miss_rate': float((occ & ~inside).sum() / occ.sum()),  # occupied centres outside the mesh
        'spill_rate': float((inside & ~occ).sum() / max((~occ).sum(), 1)),  # empty centres inside the mesh
        'thin_survival': float((inside & thin).sum() / max(thin.sum(), 1)) if thin.any() else float('nan'),
        'vanished': False,
    }


def mass_metrics(mesh: trimesh.Trimesh, occ: np.ndarray) -> dict:
    """Volume ratio and centre-of-mass drift (voxel units) of the mesh against the voxel set (uniform density)."""
    if not len(mesh.faces) or mesh.volume <= 0:
        return {'volume_ratio': 0.0, 'com_drift': float('nan')}
    voxel_com = np.argwhere(occ).mean(axis=0) + 0.5
    return {'volume_ratio': float(mesh.volume / occ.sum()), 'com_drift': float(np.linalg.norm(mesh.center_mass - voxel_com))}


def axis_aligned_area_fraction(mesh: trimesh.Trimesh, tol_deg: float = 5.0) -> float:
    """Share of the surface area whose normal is within `tol_deg` of a coordinate axis (1.0 for a blocky mesh)."""
    if not len(mesh.faces):
        return float('nan')
    n = np.abs(mesh.face_normals)
    aligned = n.max(axis=1) >= np.cos(np.radians(tol_deg))
    return float(mesh.area_faces[aligned].sum() / mesh.area_faces.sum())
