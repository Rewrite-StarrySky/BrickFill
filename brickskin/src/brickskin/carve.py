"""Carves the smooth skin into closed per-part solids that tile the skin exactly.

Part k owns the region `region_k`: the union of its voxel cubes, each extended by `delta` in every direction whose
neighbouring voxel is empty (so the smooth skin, which bulges slightly past the voxel faces, is covered). Interfaces
between two parts therefore stay on the planar voxel faces between them. Parts are cut one after another,
`part_k = remaining ∩ region_k; remaining -= part_k`, which guarantees disjoint parts whose union is the skin.
"""
from __future__ import annotations

import manifold3d as m3d
import numpy as np
import trimesh
from scipy import ndimage as ndi

from .smooth import from_manifold, to_manifold


def label_cavities(labels: np.ndarray) -> np.ndarray:
    """Part labels in which every enclosed empty cavity (free voxels with no face-connected path to the outside) takes the label of
    its nearest occupied voxel. The skin is a solid outer shell, so the volume inside a hollow body belongs to the parts around it;
    without this the carve hands all of it to the last part."""
    free = labels == 0
    comp, _ = ndi.label(np.pad(free, 1, constant_values=True))
    cavity = free & (comp[1:-1, 1:-1, 1:-1] != comp[0, 0, 0])
    if not cavity.any():
        return labels
    _, (ix, iy, iz) = ndi.distance_transform_edt(free, return_indices=True)
    out = labels.copy()
    out[cavity] = labels[ix[cavity], iy[cavity], iz[cavity]]
    return out


def part_region(labels: np.ndarray, part: int, delta: float = 1.0) -> m3d.Manifold:
    occupied = np.pad(labels > 0, 1)
    cubes = []
    for x, y, z in np.argwhere(labels == part):
        lo = np.array([x, y, z], dtype=float)
        hi = lo + 1.0
        for axis in range(3):
            step = np.zeros(3, dtype=int)
            step[axis] = 1
            if not occupied[tuple(np.array([x, y, z]) + 1 - step)]:
                lo[axis] -= delta
            if not occupied[tuple(np.array([x, y, z]) + 1 + step)]:
                hi[axis] += delta
        cubes.append(m3d.Manifold.cube(tuple(hi - lo)).translate(tuple(lo)))
    return m3d.Manifold.batch_boolean(cubes, m3d.OpType.Add)


def carve_parts(skin: trimesh.Trimesh, labels: np.ndarray, delta: float = 1.0) -> dict[int, trimesh.Trimesh]:
    """Closed solids of the skin, one per part label (small parts are cut first so they keep their own seams). Enclosed cavities are
    labelled first (`label_cavities`) so the interior of a hollow body is shared by the parts around it."""
    labels = label_cavities(labels)
    remaining = to_manifold(skin)
    if remaining.status() != m3d.Error.NoError:
        raise ValueError(f'Skin is not manifold: {remaining.status()}')
    volumes = np.bincount(labels.ravel(), minlength=int(labels.max()) + 1)
    order = sorted(range(1, int(labels.max()) + 1), key=lambda l: volumes[l])
    solids: dict[int, trimesh.Trimesh] = {}
    for i, part in enumerate(order):
        cut = remaining if i == len(order) - 1 else remaining ^ part_region(labels, part, delta)
        if cut.is_empty():
            continue
        remaining = remaining - cut
        solids[part] = from_manifold(cut)
    return dict(sorted(solids.items()))
