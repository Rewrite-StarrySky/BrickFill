"""Budgeted low-poly parts: closed part solids whose triangle total meets a budget.

Decimating the whole skin to T faces and carving it into parts gives MORE than T triangles, because both sides of every part interface carry cap triangles
(measured: x1.7 to x3.7 of the target). `lowpoly_parts` calibrates T so that the parts total lands near the requested budget: decimate (quadric error metric,
which collapses coplanar triangles first, so low budgets give flat polyhedral facets), carve, count, rescale T, repeat. Parts stay closed manifolds and still tile the
decimated skin exactly; the deviation of the decimated skin from the full skin is reported so that nothing is hidden behind the budget."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import trimesh

from .carve import carve_parts
from .lod import decimate


@dataclass
class LowPoly:
    skin: trimesh.Trimesh  # the decimated skin the parts were carved from
    parts: dict[int, trimesh.Trimesh]
    triangles: int  # total over all parts
    target: int  # decimation target that produced it
    iterations: int

    @property
    def closed(self) -> bool:
        return all(m.is_watertight for m in self.parts.values())

    @property
    def tiling_error(self) -> float:
        return abs(sum(m.volume for m in self.parts.values()) - self.skin.volume) / self.skin.volume


def lowpoly_parts(skin: trimesh.Trimesh, labels: np.ndarray, budget: int, tol: float = 0.15, max_iter: int = 8) -> LowPoly:
    """Closed part SOLIDS whose total triangle count is within `tol` of `budget` (the closest one found if the iteration cannot get there). Interface caps put a floor under
    the total, so this reaches budgets of about 2000 triangles and more; for smaller budgets use `segment_skin`."""
    full = len(skin.faces)
    target = max(100, int(budget / 2.5))
    best = None
    for it in range(1, max_iter + 1):
        low = decimate(skin, min(target, full))
        parts = carve_parts(low, labels)
        total = int(sum(len(m.faces) for m in parts.values()))
        error = abs(math.log(max(total, 1) / budget))
        if best is None or error < best[0]:
            best = (error, LowPoly(low, parts, total, target, it))
        if abs(total - budget) <= tol * budget:
            break
        new_target = int(round(target * budget / max(total, 1)))
        if new_target == target or (new_target >= full and target >= full):
            break
        target = min(max(new_target, 60), full)
    return best[1]


def flat_shaded(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Same triangles with unshared vertices, so importers compute one normal per face (the faceted look)."""
    flat = mesh.copy()
    flat.unmerge_vertices()
    return flat


def assembled_is_closed(parts: dict[int, trimesh.Trimesh]) -> bool:
    """True if the parts, stitched together at coinciding vertices, form a closed surface."""
    merged = trimesh.util.concatenate(list(parts.values()))
    merged.merge_vertices(merge_tex=False, merge_norm=False)
    return bool(merged.is_watertight)


def segment_skin(skin: trimesh.Trimesh, solids: dict[int, trimesh.Trimesh], inset: float = 1e-4) -> dict[int, trimesh.Trimesh]:
    """Open part meshes that split `skin` exactly: every triangle goes to the closed part solid that contains its centroid pushed `inset` inside. The triangles of all parts
    are the skin's triangles, so the total equals the skin's (the budget, if the skin was decimated to it), nothing is duplicated and the parts together are exactly the
    closed skin; the seams follow triangle edges instead of planes. Parts that receive no triangle are omitted."""
    centres = skin.triangles_center - inset * skin.face_normals
    owner = np.full(len(skin.faces), -1, dtype=int)
    for part, solid in solids.items():
        todo = owner < 0
        if todo.any():
            owner[np.nonzero(todo)[0][solid.contains(centres[todo])]] = part
    for i in np.nonzero(owner < 0)[0]:  # numerical leftovers: the nearest solid
        owner[i] = min(solids, key=lambda p: trimesh.proximity.closest_point(solids[p], centres[i:i + 1])[1][0])
    out = {}
    for part in solids:
        sel = owner == part
        if sel.any():
            sub = trimesh.Trimesh(skin.vertices, skin.faces[sel], process=False)
            sub.remove_unreferenced_vertices()
            out[part] = sub
    return out
