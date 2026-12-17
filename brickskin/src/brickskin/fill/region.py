"""Which bricks are editable? Rule: a brick belongs to the region when its centre voxel lies inside the selection box,
every other brick is locked. The editable voxel mask is the box plus the voxels of the region bricks, minus every voxel of
a locked brick (so bricks straddling the box boundary are never cut in half)."""
from __future__ import annotations

import numpy as np

from ..bricks import Brick


def centre_voxel(brick: Brick) -> tuple[int, int, int]:
    return brick.x + brick.h // 2, brick.y + brick.w // 2, brick.z


def split_bricks(bricks: list[Brick], box: np.ndarray) -> tuple[list[Brick], list[Brick], np.ndarray]:
    """Returns (locked bricks, region bricks, editable voxel mask)."""
    locked, inside = [], []
    for b in bricks:
        (inside if box[centre_voxel(b)] else locked).append(b)
    region = box.copy()
    for b in inside:
        region[b.slice] = True
    for b in locked:
        region[b.slice] = False
    return locked, inside, region


def box_corners(box: np.ndarray) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """(lo inclusive, hi exclusive) of an axis-aligned box mask; the V1 prompt states the region this way."""
    idx = np.argwhere(box)
    if len(idx) == 0:
        raise ValueError('Empty selection')
    lo, hi = idx.min(0), idx.max(0) + 1
    if int(box.sum()) != int(np.prod(hi - lo)):
        raise ValueError('The selection is not an axis-aligned box')
    return tuple(int(v) for v in lo), tuple(int(v) for v in hi)
