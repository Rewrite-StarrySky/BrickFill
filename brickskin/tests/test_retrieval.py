import numpy as np

from brickskin.bricks import Brick, canonical_order, occupancy
from brickskin.fill.region import split_bricks
from brickskin.fill.retrieval import RetrievalIndex

DIM = 20


def box(lo, hi):
    b = np.zeros((DIM, DIM, DIM), dtype=bool)
    b[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = True
    return b


def base():
    """Ground plate with a 4x4 tower region to be filled."""
    return [Brick(4, 4, 0, 0, 0), Brick(4, 4, 4, 0, 0), Brick(4, 4, 0, 4, 0), Brick(4, 4, 4, 4, 0)]


def test_context_matched_compatible_donor_is_pasted():
    ground = base()
    tower = [Brick(2, 2, 2, 2, 1), Brick(2, 2, 2, 2, 2)]
    good = ground + tower
    wrong_context = [Brick(2, 2, 10, 10, 0), Brick(2, 2, 10, 10, 1)]  # nothing like the target's surroundings
    floating = ground + [Brick(2, 2, 2, 2, 5)]  # fits the mask but is not connected to anything
    index = RetrievalIndex([('wrong', wrong_context), ('floating', floating), ('good', good)])
    target = ground + [Brick(1, 1, 3, 3, 1)]
    bx = box((1, 1, 1), (6, 6, 4))
    locked, inside, region = split_bricks(canonical_order(target), bx)
    res = index.fill(locked, region, bx)
    assert res['donor'] == 'good' and set(res['new']) == set(tower)
    occupancy(locked + res['new'])


def test_nothing_fits_returns_an_empty_region():
    ground = base()
    index = RetrievalIndex([('a', ground + [Brick(2, 2, 12, 12, 3)])])
    bx = box((1, 1, 1), (6, 6, 4))
    locked, _, region = split_bricks(canonical_order(ground + [Brick(1, 1, 3, 3, 1)]), bx)
    res = index.fill(locked, region, bx)
    assert res['new'] == [] and res['donor'] is None


def test_excluded_donor_is_never_used():
    ground = base()
    donor = ground + [Brick(2, 2, 2, 2, 1)]
    index = RetrievalIndex([('self', donor)])
    bx = box((1, 1, 1), (6, 6, 4))
    locked, _, region = split_bricks(canonical_order(donor), bx)
    res = index.fill(locked, region, bx, exclude='self')
    assert res['donor'] is None and res['new'] == []
    assert index.fill(locked, region, bx)['donor'] == 'self'
