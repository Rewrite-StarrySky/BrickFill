"""BrickFill V0 decoding loop (training-free): regenerate a region while every other brick stays locked.

The model writes bricks in the canonical order (z ascending, x descending, y descending). Locked bricks (outside the
region) must appear in the sequence at their canonical place, exactly as the unedited structure would have them. At
every step the candidate set is
    { valid region bricks whose key lies between the last emitted brick and the next locked brick }  U  { next locked brick }
(plus end-of-sequence once no locked brick is left). The session picks one candidate according to the language
model's probabilities. Choosing the locked brick means "no more region bricks before it"; so the model alone decides
how much to build, nothing is rejected or rolled back, and locked bricks are emitted verbatim.
"""
from __future__ import annotations

from typing import Protocol

import numpy as np

from ..bricks import Brick, canonical_order, occupancy
from .candidates import valid_bricks


class Session(Protocol):
    def choose(self, options: list[Brick], allow_eos: bool) -> Brick | None:
        """Picks one of `options` (or None = end of sequence, only if `allow_eos`) and appends it to the context."""


def is_supported(brick: Brick, occupied: np.ndarray) -> bool:
    """Not floating (upstream `brick_floats`): on the ground, or some occupied voxel directly below or above its footprint."""
    if brick.z == 0:
        return True
    x, y = slice(brick.x, brick.x + brick.h), slice(brick.y, brick.y + brick.w)
    if occupied[x, y, brick.z - 1].any():
        return True
    return brick.z + 1 < occupied.shape[2] and bool(occupied[x, y, brick.z + 1].any())


def region_decode(session: Session, locked: list[Brick], region: np.ndarray, prefix: list[Brick] = (), max_new: int = 400,
                  require_support: bool = False) -> list[Brick]:
    """V1 decoding: the (fine-tuned) model already sees the locked bricks in its prompt, so it only writes the bricks of
    `region` (canonical order, end-of-sequence = done). The candidates are the valid bricks of the free region after the
    last emitted one. `prefix` (bricks kept from an earlier attempt, a prefix of its output) is written first, verbatim.
    Returns prefix + new bricks."""
    occupied = occupancy(locked, region.shape[0]) if locked else np.zeros(region.shape, dtype=bool)
    if (occupied & region).any():
        raise ValueError('The editable region overlaps locked bricks')
    free = region & ~occupied
    new: list[Brick] = []
    last = None
    for b in prefix:
        if not free[b.slice].all():
            raise ValueError(f'Prefix brick {b} does not fit the free region')
        session.choose([b], allow_eos=False)
        new.append(b)
        free[b.slice] = False
        occupied[b.slice] = True
        last = b.sort_key
    while len(new) < max_new:
        options = valid_bricks(free, after=last)
        if require_support:
            options = [b for b in options if is_supported(b, occupied)]
        chosen = session.choose(options, allow_eos=True)
        if chosen is None:
            break
        new.append(chosen)
        free[chosen.slice] = False
        occupied[chosen.slice] = True
        last = chosen.sort_key
    return new


def interleaved_decode(session: Session, locked: list[Brick], region: np.ndarray, max_new: int = 400,
                       require_support: bool = False) -> list[Brick]:
    """Returns the new bricks (canonical order) generated inside `region` (bool [x, y, z]).

    `region` must not overlap the locked bricks; new bricks never collide with locked or earlier new bricks.
    With `require_support`, new bricks must also rest on (or hang from) another brick: a floating brick can never be
    stable, so excluding it from the candidates saves the physics-aware rollback from regenerating the structure."""
    locked = canonical_order(locked)
    occupied = occupancy(locked, region.shape[0]) if locked else np.zeros(region.shape, dtype=bool)
    if (occupied & region).any():
        raise ValueError('The editable region overlaps locked bricks')
    free = region & ~occupied
    new: list[Brick] = []
    next_locked, last = 0, None
    while len(new) < max_new:
        upcoming = locked[next_locked] if next_locked < len(locked) else None
        options = valid_bricks(free, after=last, before=upcoming.sort_key if upcoming else None)
        if require_support:
            options = [b for b in options if is_supported(b, occupied)]
        if upcoming is not None:
            options.append(upcoming)
        chosen = session.choose(options, allow_eos=upcoming is None)
        if chosen is None:
            break
        if upcoming is not None and chosen == upcoming:
            next_locked += 1
            last = upcoming.sort_key
            continue
        new.append(chosen)
        free[chosen.slice] = False
        occupied[chosen.slice] = True
        last = chosen.sort_key
    return new
