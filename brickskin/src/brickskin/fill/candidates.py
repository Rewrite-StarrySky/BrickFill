"""Candidate bricks for BrickFill: every brick that fits entirely into the free region and whose position in the
canonical generation order (z ascending, x descending, y descending) lies strictly between two keys."""
from __future__ import annotations

import numpy as np

from ..bricks import Brick

BRICK_DIMS = [(2, 4), (4, 2), (2, 6), (6, 2), (1, 2), (2, 1), (1, 4), (4, 1), (1, 6), (6, 1), (1, 8), (8, 1), (1, 1), (2, 2)]
Key = tuple[int, int, int]


def valid_bricks(free: np.ndarray, after: Key | None = None, before: Key | None = None,
                 dims: list[tuple[int, int]] = BRICK_DIMS) -> list[Brick]:
    """All bricks with footprint inside `free` (bool [x, y, z]) and `after < sort_key < before` (either bound optional)."""
    X, Y, Z = free.shape
    integral = np.zeros((X + 1, Y + 1, Z), dtype=np.int32)  # per-layer 2D summed-area table
    integral[1:, 1:, :] = free.cumsum(0).cumsum(1)
    bricks: list[Brick] = []
    for h, w in dims:
        if h > X or w > Y:
            continue
        xs, ys = np.arange(X - h + 1)[:, None], np.arange(Y - w + 1)[None, :]
        window = (integral[xs + h, ys + w] - integral[xs, ys + w] - integral[xs + h, ys] + integral[xs, ys])
        x, y, z = np.nonzero(window == h * w)
        if after is not None or before is not None:
            keep = np.ones(len(x), dtype=bool)
            if after is not None:
                keep &= (z > after[0]) | ((z == after[0]) & ((-x > after[1]) | ((-x == after[1]) & (-y > after[2]))))
            if before is not None:
                keep &= (z < before[0]) | ((z == before[0]) & ((-x < before[1]) | ((-x == before[1]) & (-y < before[2]))))
            x, y, z = x[keep], y[keep], z[keep]
        bricks.extend(Brick(h, w, int(a), int(b), int(c)) for a, b, c in zip(x, y, z))
    return bricks
