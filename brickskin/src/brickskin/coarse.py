"""Coarse level of the part hierarchy: keep recognisable primitives, merge irregular patches.

The fine decomposition (`parts.box_decomposition`) cuts thin-walled, curved or ornate bodies into patches that mean nothing to a designer. The coarse level
  1. joins fragments of the same role that touch each other (a back cut into pieces is one back),
  2. keeps a part as a *primitive* if it carries a role tag (leg, seat, top, back, arm, base) or is box-like (bounding box >= `box_fill` full) and not small,
  3. turns every face-connected group of the remaining patch voxels into ONE part,
  4. lets parts smaller than `tiny_fraction` of the object join the neighbour they touch most (role-tagged parts only if they are specks of < 4 voxels).
It does not add meaning, it removes false structure: an irregular body becomes a few large honest parts instead of many arbitrary ones. Whether the result agrees
with what people call a part is measured against human labels (E2), not asserted here."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from .parts import _interface_areas, part_infos
from .roles import part_roles


def _merge_same_role_neighbours(labels: np.ndarray) -> np.ndarray:
    out = labels.copy()
    while True:
        roles = part_roles(out)
        areas = _interface_areas(out)
        pair = next(((a, b) for (a, b), _ in sorted(areas.items(), key=lambda kv: -kv[1])
                     if roles.get(a, 'part') == roles.get(b, 'part') != 'part'), None)
        if pair is None:
            return out
        out[out == pair[1]] = pair[0]


def coarsen_parts(labels: np.ndarray, min_fraction: float = 0.025, box_fill: float = 0.85, tiny_fraction: float = 0.03) -> np.ndarray:
    if len(part_infos(labels)) <= 1:
        return labels.copy()
    out = _merge_same_role_neighbours(labels)
    infos = {p.label: p for p in part_infos(out)}
    roles = part_roles(out)
    total = int((out > 0).sum())
    tiny = max(8, int(round(tiny_fraction * total)))

    def primitive(p) -> bool:
        return roles.get(p.label, 'part') != 'part' or (p.volume / float(np.prod(p.shape)) >= box_fill and p.volume >= min_fraction * total)

    keep = [l for l, p in infos.items() if primitive(p)]
    patches = (out > 0) & ~np.isin(out, keep)
    groups, n = ndi.label(patches)  # face-connected groups of patch voxels
    base = int(out.max())
    for g in range(1, n + 1):
        out[groups == g] = base + g

    while True:  # tiny parts (slivers, small groups) join the neighbour they share the most faces with; role-tagged parts (legs, arms ...) only if they are specks
        volumes = np.bincount(out.ravel())
        roles_now = part_roles(out)
        small = [l for l in range(1, len(volumes))
                 if 0 < volumes[l] < (tiny if roles_now.get(l, 'part') == 'part' else 4)]
        if not small:
            break
        areas = _interface_areas(out)
        merged = False
        for l in sorted(small, key=lambda k: volumes[k]):
            options = {(b if a == l else a): area for (a, b), area in areas.items() if l in (a, b)}
            if options:
                out[out == l] = max(options, key=options.get)
                merged = True
                break
        if not merged:
            break
    _, relabelled = np.unique(out[out > 0], return_inverse=True)
    result = np.zeros_like(out)
    result[out > 0] = relabelled + 1
    return result.astype(labels.dtype)
