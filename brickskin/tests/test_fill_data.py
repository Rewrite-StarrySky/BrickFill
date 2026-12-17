from pathlib import Path

import numpy as np
import pytest

from brickskin.bricks import canonical_order, occupancy, parse_bricks
from brickskin.fill.data import fill_instruction, make_fim_example

DATA_DIR = Path(__file__).resolve().parents[2] / 'data' / 'StableText2Brick'
pytestmark = pytest.mark.skipif(not DATA_DIR.exists(), reason='StableText2Brick not downloaded')


@pytest.fixture(scope='module')
def structures():
    from brickskin.data import load_structures
    return load_structures(str(DATA_DIR), 'test', limit=120)


@pytest.mark.parametrize('mode', ['box', 'suffix', 'part'])
def test_fim_example_is_a_lossless_partition_of_the_structure(structures, mode):
    rng = np.random.default_rng(0)
    made = 0
    for s in structures:
        ex = make_fim_example(s.bricks, s.captions[0], rng, mode)
        if ex is None:
            continue
        made += 1
        user, answer = ex['messages'][1]['content'], ex['messages'][2]['content']
        locked_txt = user.split('### Existing bricks (do not change):\n')[1].split('### Region to fill')[0]
        locked, target = parse_bricks(locked_txt), parse_bricks(answer)
        assert canonical_order(locked + target) == canonical_order(s.bricks)  # nothing lost, nothing duplicated
        assert target == canonical_order(target) and locked == canonical_order(locked)
        assert len(locked) == ex['n_locked'] and len(target) == ex['n_target'] and len(target) > 0
        occupancy(locked + target)  # no overlaps
        assert s.captions[0] in user
    assert made >= 60


def test_instruction_mentions_region_bounds():
    text = fill_instruction('a chair', [], (1, 2, 0), (5, 6, 3))
    assert 'x in [1, 5), y in [2, 6), z in [0, 3)' in text and text.endswith('### Input:\na chair')


def test_region_map_marks_locked_voxels_in_generation_order():
    from brickskin.bricks import Brick
    from brickskin.fill.data import region_map
    locked = [Brick(2, 1, 3, 5, 1)]  # occupies x = 3, 4 at y = 5, z = 1
    text = region_map(locked, (2, 4, 0), (6, 7, 2))
    rows = text.splitlines()
    assert rows[0] == 'z=0' and rows[5] == 'z=1'  # 4 rows of x per layer (x = 5, 4, 3, 2)
    layer1 = {r.split()[0]: r.split()[1] for r in rows[6:10]}
    assert layer1 == {'x=5': '...', 'x=4': '.#.', 'x=3': '.#.', 'x=2': '...'}  # columns y = 6, 5, 4
    assert set(''.join(r.split()[1] for r in rows[1:5])) == {'.'}  # layer 0 is free
    assert 'omitted' in region_map([], (0, 0, 0), (20, 20, 10))


def test_instruction_with_map_keeps_the_locked_list_parsable(structures):
    rng = np.random.default_rng(1)
    for s in structures:
        ex = make_fim_example(s.bricks, s.captions[0], rng, 'part', with_map=True)
        if ex is None:
            continue
        user = ex['messages'][1]['content']
        assert '### Region map' in user and user.index('### Region map') < user.index('### Input:')
        locked_txt = user.split('### Existing bricks (do not change):\n')[1].split('### Region to fill')[0]
        assert len(parse_bricks(locked_txt)) == ex['n_locked']
        return
    raise AssertionError('no example made')
