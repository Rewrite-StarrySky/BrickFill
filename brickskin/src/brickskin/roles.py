"""Rule-based role tags for parts (leg / seat / top / back / arm / base / part).

Purely geometric heuristics on the part boxes of the decomposition: no learning, no category label. They are meant for furniture and
similar props and are **unvalidated guesses** until E2 compares them with the teammates' labels; anything that matches no rule stays
`part`. A tag is a hint for naming nodes and choosing sockets, never a guarantee.

  leg   slender column that stands on the ground (footprint <= 3 voxels, at least 1.5x taller than wide)
  slab  the largest thin horizontal plate (<= 4 layers, covers >= 25% of the object footprint):
          base  if it lies on the ground, otherwise
          seat  if a back stands on it, otherwise top
  back  thin plate (<= 2 voxels thick, >= 3 tall) standing on the slab and spanning >= 60% of its width: along the long side of an
        elongated slab, the tallest plate on a square one
  arm   any other such plate, rising no more than 6 layers above the slab
"""
from __future__ import annotations

import numpy as np

from .parts import PartInfo, part_infos

ROLES = ('leg', 'seat', 'top', 'back', 'arm', 'base', 'part')


def _overlap(a_lo: int, a_hi: int, b_lo: int, b_hi: int) -> int:
    return max(0, min(a_hi, b_hi) - max(a_lo, b_lo))


def part_roles(labels: np.ndarray) -> dict[int, str]:
    infos = {p.label: p for p in part_infos(labels)}
    if not infos:
        return {}
    roles = {l: 'part' for l in infos}
    occ = np.argwhere(labels > 0)
    obj_dx, obj_dy = (occ.max(0) - occ.min(0) + 1)[:2]

    def size(p: PartInfo):
        return p.shape

    for l, p in infos.items():  # legs
        dx, dy, dz = size(p)
        if p.on_ground and max(dx, dy) <= 3 and dz >= 2 and dz >= 1.5 * max(dx, dy):
            roles[l] = 'leg'

    slabs = [p for l, p in infos.items() if roles[l] == 'part' and size(p)[2] <= 4 and size(p)[0] * size(p)[1] >= 0.25 * obj_dx * obj_dy]
    slab = max(slabs, key=lambda p: size(p)[0] * size(p)[1]) if slabs else None

    if slab is not None:
        sx, sy, _ = size(slab)
        long_axis = 0 if sx >= sy else 1
        candidates = []  # thin plates standing on the slab, spanning most of its width along their own direction
        for l, p in infos.items():
            if l == slab.label or roles[l] != 'part':
                continue
            d = size(p)
            thin_axis = 0 if d[0] <= d[1] else 1
            across = 1 - thin_axis
            if d[thin_axis] > 2 or d[2] < 2 or p.lo[2] < slab.hi[2] - 1:
                continue
            spans = _overlap(p.lo[across], p.hi[across], slab.lo[across], slab.hi[across]) >= 0.6 * size(slab)[across]
            touches = _overlap(p.lo[thin_axis], p.hi[thin_axis], slab.lo[thin_axis], slab.hi[thin_axis]) > 0
            if spans and touches:
                candidates.append((l, across, d[2]))
        backs = []
        if candidates:
            if max(sx, sy) >= 1.25 * min(sx, sy):  # elongated seat (sofa, bench): the back runs along the long side
                backs = [l for l, across, dz in candidates if across == long_axis and dz >= 3]
            else:  # square seat: the tallest plate is the back
                tallest = max(dz for _, _, dz in candidates)
                backs = [l for l, _, dz in candidates if dz >= max(3, tallest - 1)]
        for l, _, dz in candidates:
            if l in backs:
                roles[l] = 'back'
            elif infos[l].hi[2] <= slab.hi[2] + 6:
                roles[l] = 'arm'
        roles[slab.label] = 'base' if slab.on_ground else ('seat' if backs else 'top')
    return roles
