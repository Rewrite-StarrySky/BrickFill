import numpy as np
import pytest

from brickskin.bricks import Brick, canonical_order
from brickskin.fill.decode import region_decode
from brickskin.fill.region import split_bricks
from brickskin.physics import apply_variant, build_asset, grounded_bricks
from brickskin.variants import generate_variants, is_pure, part_box, region_iou
from test_physics import table, same_asset


class RandomSession:
    def __init__(self, seed, stop=0.03):
        self.rng, self.stop = np.random.default_rng(seed), stop

    def choose(self, options, allow_eos):
        if allow_eos and (not options or self.rng.random() < self.stop):
            return None
        return options[self.rng.integers(len(options))]


class FakeEditor:
    """Stands in for BrickFillGPT.edit: random valid, supported bricks inside the region; stability = connectivity."""

    def edit(self, caption, bricks, box, seed=0):
        locked, _, region = split_bricks(bricks, box)
        new = region_decode(RandomSession(seed), locked, region, require_support=True)
        stable = bool(grounded_bricks(canonical_order(locked + new)).all())
        return {'new': new, 'stable': stable, 'n_regenerations': 0, 'seconds': 0.0}


@pytest.fixture(scope='module')
def asset():
    return build_asset(*table())


def test_part_box_and_purity(asset):
    box, (lo, hi) = part_box(asset, 1)
    assert (lo, hi) == ((0, 0, 0), (2, 2, 4)) and is_pure(asset, 1, box)
    box5, (lo5, hi5) = part_box(asset, 5)
    assert (lo5, hi5) == ((0, 0, 4), (8, 8, 6)) and is_pure(asset, 5, box5)


def test_impure_region_is_reported_not_overwritten():
    bricks = [Brick(2, 2, 0, 0, 0), Brick(1, 1, 5, 5, 0), Brick(2, 2, 2, 2, 0)]
    asset = build_asset(bricks, [1, 1, 2])  # part 1's bounding box swallows the brick of part 2
    box, _ = part_box(asset, 1)
    assert not is_pure(asset, 1, box)
    variants, stats = generate_variants(FakeEditor(), asset, 1, 'anything')
    assert variants == [] and 'impure' in stats['skipped']


def test_region_iou():
    a = [Brick(2, 2, 0, 0, 0)]
    assert region_iou(a, a) == 1.0
    assert region_iou(a, [Brick(2, 2, 1, 0, 0)]) == pytest.approx(2 / 6)
    assert region_iou(a, [Brick(2, 2, 4, 4, 0)]) == 0.0


def test_generated_variants_are_stable_distinct_and_apply_cleanly(asset):
    variants, stats = generate_variants(FakeEditor(), asset, 5, 'a table top', k=3, max_tries=40)
    assert stats['tried'] <= 40 and len(variants) >= 1, stats
    for i, v in enumerate(variants):
        assert v.stable and v.iou_to_original <= 0.95
        assert all(region_iou(v.new, w.new) <= 0.95 for w in variants[:i])
        edited, report = apply_variant(asset, 5, v.new, remove=v.remove)
        scratch = build_asset([b for b, p in zip(asset.bricks, asset.brick_part) if p != 5] + v.new,
                              [p for p in asset.brick_part if p != 5] + [5] * len(v.new))
        same_asset(edited, scratch)
        assert edited.stability['stable']  # the variant was accepted as grounded, and the rest is unchanged
        for leg in (1, 2, 3, 4):
            assert edited.mass[leg] == asset.mass[leg]
