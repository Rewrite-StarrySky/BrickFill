from pathlib import Path

import numpy as np
import pytest

from brickskin.bricks import Brick, bricks_to_txt, brick_id_grid, canonical_order, occupancy, parse_bricks

DATA_DIR = Path(__file__).resolve().parents[2] / 'data' / 'StableText2Brick'


def test_txt_roundtrip():
    text = '2x4 (3,5,1)\n1x1 (0,19,0)\n'
    bricks = parse_bricks(text)
    assert bricks == [Brick(2, 4, 3, 5, 1), Brick(1, 1, 0, 19, 0)]
    assert bricks_to_txt(bricks) == text
    assert Brick.from_txt('2x4 (3,5,1)\n') == bricks[0]
    with pytest.raises(ValueError):
        Brick.from_txt('2 by 4 at 3,5,1')


def test_occupancy_and_id_grid():
    bricks = [Brick(2, 4, 3, 5, 1), Brick(1, 1, 0, 19, 0)]
    occ = occupancy(bricks)
    assert occ.shape == (20, 20, 20) and occ.sum() == 2 * 4 + 1
    ids = brick_id_grid(bricks)
    assert ids[3, 5, 1] == 1 and ids[0, 19, 0] == 2 and (ids > 0).sum() == occ.sum()


def test_occupancy_rejects_overlap_and_out_of_bounds():
    with pytest.raises(ValueError):
        occupancy([Brick(2, 2, 0, 0, 0), Brick(1, 1, 1, 1, 0)])
    with pytest.raises(ValueError):
        occupancy([Brick(2, 4, 19, 0, 0)])  # x spans 19..20: one stud outside the 20-wide grid
    occupancy([Brick(2, 4, 18, 0, 0)])  # x spans 18..19: fits


def test_canonical_order_is_z_up_then_x_down_then_y_down():
    shuffled = [Brick(1, 1, 0, 0, 1), Brick(1, 1, 2, 3, 0), Brick(1, 1, 2, 5, 0), Brick(1, 1, 4, 0, 0)]
    assert canonical_order(shuffled) == [Brick(1, 1, 4, 0, 0), Brick(1, 1, 2, 5, 0), Brick(1, 1, 2, 3, 0), Brick(1, 1, 0, 0, 1)]


@pytest.mark.skipif(not DATA_DIR.exists(), reason='StableText2Brick not downloaded')
def test_dataset_structures_are_in_canonical_order():
    from brickskin.data import load_structures
    structures = load_structures(str(DATA_DIR), 'test', limit=300)
    assert all(canonical_order(s.bricks) == s.bricks for s in structures)
    assert all(occupancy(s.bricks).sum() > 0 for s in structures)
    assert np.mean([len(s.bricks) for s in structures]) > 20
