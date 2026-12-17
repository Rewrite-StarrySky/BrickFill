import numpy as np
import pytest

from brickskin.bricks import Brick, canonical_order, occupancy
from brickskin.fill.candidates import BRICK_DIMS, valid_bricks
from brickskin.fill.decode import interleaved_decode, is_supported, region_decode
from brickskin.fill.region import box_corners, split_bricks

DIM = 20


def random_structure(seed: int, n: int = 60) -> list[Brick]:
    """Random non-overlapping bricks (stability is irrelevant for the decoding logic)."""
    rng = np.random.default_rng(seed)
    occ = np.zeros((DIM, DIM, DIM), dtype=bool)
    bricks = []
    for _ in range(n * 20):
        h, w = BRICK_DIMS[rng.integers(len(BRICK_DIMS))]
        x, y, z = rng.integers(0, DIM - h + 1), rng.integers(0, DIM - w + 1), rng.integers(0, 6)
        b = Brick(h, w, int(x), int(y), int(z))
        if not occ[b.slice].any():
            occ[b.slice] = True
            bricks.append(b)
        if len(bricks) >= n:
            break
    return canonical_order(bricks)


def box_region(lo, hi) -> np.ndarray:
    region = np.zeros((DIM, DIM, DIM), dtype=bool)
    region[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = True
    return region


def split(bricks, box):
    locked, inside, region = split_bricks(bricks, box)
    return locked, inside, region


class RandomSession:
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.emitted: list[Brick] = []

    def choose(self, options, allow_eos):
        if allow_eos and (not options or self.rng.random() < 0.15):
            return None
        pick = options[self.rng.integers(len(options))]
        self.emitted.append(pick)
        return pick


class OracleSession:
    """Always continues with the next brick of the unedited structure (what a perfect model would do)."""

    def __init__(self, target):
        self.remaining = list(canonical_order(target))
        self.emitted: list[Brick] = []

    def choose(self, options, allow_eos):
        if not self.remaining:
            assert allow_eos
            return None
        brick = self.remaining.pop(0)
        assert brick in options, f'the true next brick {brick} is not among the candidates'
        self.emitted.append(brick)
        return brick


def test_valid_bricks_respect_free_cells_and_key_bounds():
    free = np.zeros((DIM, DIM, DIM), dtype=bool)
    free[2:6, 3:7, 1:3] = True
    free[4, 4, 1] = False
    after, before = (1, -5, -5), (2, -3, -4)
    bricks = valid_bricks(free, after=after, before=before)
    assert bricks and all(free[b.slice].all() for b in bricks)
    assert all(after < b.sort_key < before for b in bricks)
    assert len(valid_bricks(free)) > len(bricks)
    assert valid_bricks(np.zeros_like(free)) == []


@pytest.mark.parametrize('seed', range(8))
def test_locked_bricks_are_emitted_verbatim_in_canonical_order_and_new_bricks_stay_inside(seed):
    structure = random_structure(seed)
    locked, _, region = split(structure, box_region((3, 3, 0), (14, 14, 4)))
    session = RandomSession(seed)
    new = interleaved_decode(session, locked, region)
    keys = [b.sort_key for b in session.emitted]
    assert keys == sorted(keys) and len(set(keys)) == len(keys)  # strictly increasing canonical order
    assert [b for b in session.emitted if b in set(locked)] == locked  # every locked brick, once, verbatim
    assert all(region[b.slice].all() for b in new)
    occupancy(locked + new)  # raises if anything overlaps or leaves the grid


@pytest.mark.parametrize('seed', range(6))
def test_oracle_reconstructs_the_removed_region_exactly(seed):
    structure = random_structure(100 + seed, n=80)
    locked, inside, region = split(structure, box_region((2, 2, 0), (12, 12, 3)))
    assert inside and locked, 'the test box should split the structure'
    assert canonical_order(locked + inside) == structure  # the split is a partition (no brick is dropped or cut)
    session = OracleSession(structure)
    new = interleaved_decode(session, locked, region)
    assert canonical_order(new) == canonical_order(inside)
    assert session.emitted == structure


@pytest.mark.parametrize('seed', range(6))
def test_require_support_never_places_floating_bricks(seed):
    structure = random_structure(200 + seed, n=70)
    locked, _, region = split(structure, box_region((2, 2, 1), (16, 16, 8)))
    session = RandomSession(seed)
    new = interleaved_decode(session, locked, region, require_support=True)
    occupied = occupancy(locked)
    for b in new:  # in generation order: each new brick rests on / hangs from something already there
        assert is_supported(b, occupied)
        occupied[b.slice] = True


def test_is_supported_rules():
    occupied = np.zeros((DIM, DIM, DIM), dtype=bool)
    occupied[3:5, 3:5, 2] = True
    assert is_supported(Brick(1, 1, 5, 5, 0), occupied)  # ground
    assert is_supported(Brick(2, 2, 3, 3, 3), occupied)  # sits on the brick below
    assert is_supported(Brick(1, 1, 4, 4, 1), occupied)  # hangs from the brick above
    assert not is_supported(Brick(1, 1, 10, 10, 5), occupied)  # floating


def test_empty_region_just_replays_the_locked_bricks():
    structure = random_structure(3)
    session = RandomSession(0)
    new = interleaved_decode(session, structure, np.zeros((DIM, DIM, DIM), dtype=bool))
    assert new == [] and session.emitted == structure


def test_region_overlapping_locked_bricks_is_rejected():
    structure = random_structure(4)
    with pytest.raises(ValueError):
        interleaved_decode(RandomSession(), structure, box_region((0, 0, 0), (DIM, DIM, DIM)))


@pytest.mark.parametrize('seed', range(6))
def test_v1_region_decode_writes_only_region_bricks_in_canonical_order(seed):
    structure = random_structure(300 + seed, n=70)
    locked, _, region = split(structure, box_region((2, 2, 0), (14, 14, 4)))
    session = RandomSession(seed)
    new = region_decode(session, locked, region, require_support=True)
    assert session.emitted == new  # nothing but the new bricks goes through the model (the prompt holds the locked ones)
    keys = [b.sort_key for b in new]
    assert keys == sorted(keys) and len(set(keys)) == len(keys)
    assert all(region[b.slice].all() for b in new)
    occupied = occupancy(locked)
    for b in new:
        assert is_supported(b, occupied)
        occupied[b.slice] = True
    occupancy(locked + new)  # no overlap, nothing leaves the grid


@pytest.mark.parametrize('seed', range(6))
def test_v1_oracle_reconstructs_the_removed_region_exactly(seed):
    structure = random_structure(400 + seed, n=80)
    locked, inside, region = split(structure, box_region((2, 2, 0), (12, 12, 3)))
    assert inside and locked
    new = region_decode(OracleSession(inside), locked, region)
    assert canonical_order(new) == canonical_order(inside)


def test_v1_prefix_is_written_first_and_verbatim():
    structure = random_structure(7, n=80)
    locked, inside, region = split(structure, box_region((2, 2, 0), (12, 12, 3)))
    prefix = canonical_order(inside)[:3]
    session = RandomSession(1)
    new = region_decode(session, locked, region, prefix=prefix)
    assert new[:3] == prefix and session.emitted[:3] == prefix
    keys = [b.sort_key for b in new]
    assert keys == sorted(keys) and len(set(keys)) == len(keys)


def test_v1_prefix_must_fit_and_region_must_not_overlap_locked():
    structure = random_structure(8)
    locked, inside, region = split(structure, box_region((2, 2, 0), (12, 12, 3)))
    with pytest.raises(ValueError):
        region_decode(RandomSession(), locked, region, prefix=[locked[0]])
    with pytest.raises(ValueError):
        region_decode(RandomSession(), structure, box_region((0, 0, 0), (DIM, DIM, DIM)))


def test_box_corners():
    assert box_corners(box_region((1, 2, 3), (5, 9, 4))) == ((1, 2, 3), (5, 9, 4))
    bad = box_region((1, 2, 3), (5, 9, 4))
    bad[2, 3, 3] = False
    with pytest.raises(ValueError):
        box_corners(bad)
    with pytest.raises(ValueError):
        box_corners(np.zeros((DIM, DIM, DIM), dtype=bool))
