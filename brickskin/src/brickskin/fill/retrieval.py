"""Kit-bash retrieval baseline for region filling: paste the bricks of a region from another structure.

No model, no training. Donors are structures of the same category. A donor is scored only by how well its surroundings match the
locked bricks (IoU of the occupancy in a ring around the box) -- never by the original region, so it is a fair non-oracle baseline.
Compatible donors (their region bricks fit the editable mask without collisions and everything stays connected to the ground)
are tried in order of that score; the first one wins. If none fits, the region stays empty."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from ..bricks import Brick, DIM, canonical_order, grounded_bricks, occupancy
from .region import split_bricks


class RetrievalIndex:
    def __init__(self, donors: list[tuple[str, list[Brick]]]):
        """`donors`: (structure id, bricks). Occupancy grids are stacked once."""
        self.ids = [d[0] for d in donors]
        self.bricks = [canonical_order(d[1]) for d in donors]
        self.occ = np.stack([occupancy(b) for b in self.bricks]) if donors else np.zeros((0, DIM, DIM, DIM), dtype=bool)

    def rank(self, locked: list[Brick], box: np.ndarray, ring: int = 2, exclude: str | None = None) -> np.ndarray:
        """Donor indices, best context match first (IoU of occupancy in the ring around `box`)."""
        context = occupancy(locked) if locked else np.zeros((DIM,) * 3, dtype=bool)
        around = ndi.binary_dilation(box, iterations=ring) & ~box
        mine = context[around]
        theirs = self.occ[:, around]
        union = (theirs | mine).sum(axis=1)
        score = np.where(union > 0, (theirs & mine).sum(axis=1) / np.maximum(union, 1), 0.0)
        order = np.argsort(-score, kind='stable')
        if exclude is not None:  # e.g. the structure being edited: never paste from itself
            order = np.array([i for i in order if self.ids[i] != exclude], dtype=int)
        return order

    def fill(self, locked: list[Brick], region: np.ndarray, box: np.ndarray, max_tries: int = 300, exclude: str | None = None) -> dict:
        """Region bricks pasted from the best compatible donor: {'new', 'donor', 'tried'}; `new` is empty if nothing fits."""
        locked_occ = occupancy(locked) if locked else np.zeros((DIM,) * 3, dtype=bool)
        for tried, i in enumerate(self.rank(locked, box, exclude=exclude)[:max_tries], start=1):
            _, inside, _ = split_bricks(self.bricks[i], box)
            if not inside:
                continue
            if any(not region[b.slice].all() or locked_occ[b.slice].any() for b in inside):
                continue
            if not grounded_bricks(canonical_order(locked + inside)).all():
                continue
            return {'new': inside, 'donor': self.ids[i], 'tried': tried}
        return {'new': [], 'donor': None, 'tried': min(max_tries, len(self.ids))}
