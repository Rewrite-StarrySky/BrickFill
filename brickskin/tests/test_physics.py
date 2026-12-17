from itertools import combinations

import numpy as np
import pytest

from brickskin.bricks import Brick, canonical_order, occupancy
from brickskin.parts import Box
from brickskin.physics import (DEFAULT_DENSITY, STUD_M, apply_variant, build_asset, grounded_bricks, initial_brick_parts,
                               labels_from_bricks, mass_props, merge_colliders, skin_collider_gap, stability_report)
from brickskin.smooth import SkinConfig

Z = 1.2


def table():
    """Four 2x2 legs (4 layers high) under an 8x8 slab of two interlocked layers (strips along x, then along y): parts 1-4 are the
    legs, 5 the slab. Two identical layers would leave the middle strips without any stud contact to the legs."""
    bricks, parts = [], []
    for leg, (x, y) in enumerate([(0, 0), (6, 0), (0, 6), (6, 6)], start=1):
        for z in range(4):
            bricks.append(Brick(2, 2, x, y, z))
            parts.append(leg)
    for x in (0, 4):
        for y in (0, 2, 4, 6):
            bricks.append(Brick(4, 2, x, y, 4))
            parts.append(5)
    for x in (0, 2, 4, 6):
        for y in (0, 4):
            bricks.append(Brick(2, 4, x, y, 5))
            parts.append(5)
    order = sorted(range(len(bricks)), key=lambda i: bricks[i].sort_key)
    return [bricks[i] for i in order], [parts[i] for i in order]


def slab_variant(kind: str) -> list[Brick]:
    if kind == 'retile':  # same voxels, the two layers swap their tilings
        return ([Brick(2, 4, x, y, 4) for x in (0, 2, 4, 6) for y in (0, 4)]
                + [Brick(4, 2, x, y, 5) for x in (0, 4) for y in (0, 2, 4, 6)])
    if kind == 'taller':  # one more layer on top
        return slab_variant('retile') + [Brick(2, 4, x, y, 6) for x in (0, 2, 4, 6) for y in (0, 4)]
    if kind == 'thinner':  # a single layer: the two middle strips lose every stud contact to the legs
        return [Brick(4, 2, x, y, 4) for x in (0, 4) for y in (0, 2, 4, 6)]
    raise ValueError(kind)


@pytest.fixture(scope='module')
def asset():
    bricks, parts = table()
    return build_asset(bricks, parts)


def test_mass_and_centre_of_mass_of_the_table(asset):
    assert asset.total.voxels == 4 * 16 + 128
    assert asset.total.mass_kg == pytest.approx(192 * STUD_M ** 3 * Z * DEFAULT_DENSITY)
    assert asset.total.com_m == pytest.approx((0.2, 0.2, 4.0 * STUD_M * Z))
    assert asset.mass[5].voxels == 128 and asset.mass[1].voxels == 16
    assert sum(m.mass_kg for m in asset.mass.values()) == pytest.approx(asset.total.mass_kg, rel=1e-12)
    weighted = sum(np.array(m.com_m) * m.mass_kg for m in asset.mass.values()) / asset.total.mass_kg
    assert weighted == pytest.approx(asset.total.com_m, abs=1e-12)


def test_mass_props_empty_mask():
    assert mass_props(np.zeros((4, 4, 4), dtype=bool)).mass_kg == 0.0


@pytest.mark.parametrize('seed', range(6))
def test_merge_colliders_is_an_exact_disjoint_cover(seed):
    rng = np.random.default_rng(seed)
    mask = np.zeros((10, 10, 10), dtype=bool)
    for _ in range(6):
        lo = rng.integers(0, 6, 3)
        mask[tuple(slice(l, l + int(s)) for l, s in zip(lo, rng.integers(1, 5, 3)))] = True
    boxes = merge_colliders(mask)
    count = np.zeros(mask.shape, dtype=int)
    for b in boxes:
        count[b.slices] += 1
    assert np.array_equal(count, mask.astype(int))  # each occupied voxel in exactly one box, nothing else covered
    assert len(boxes) <= mask.sum()


def test_colliders_of_the_table_are_few_and_cover_every_part(asset):
    assert asset.n_colliders == 5  # four legs and the slab are each one box
    for p, boxes in asset.colliders.items():
        covered = np.zeros(asset.labels.shape, dtype=bool)
        for b in boxes:
            covered[b.slices] = True
        assert np.array_equal(covered, asset.labels == p)
    assert asset.n_colliders < len(asset.bricks)


def reference_grounded(bricks):
    """Upstream `connectivity_score`, re-implemented naively (all pairs, networkx-free union via repeated sweeps)."""
    def connected(b1, b2):
        if b1.z > b2.z:
            b1, b2 = b2, b1
        return b1.z == b2.z - 1 and b1.x < b2.x + b2.h and b1.x + b1.h > b2.x and b1.y < b2.y + b2.w and b1.y + b1.w > b2.y

    reached = {i for i, b in enumerate(bricks) if b.z == 0}
    edges = [(i, j) for (i, a), (j, b) in combinations(enumerate(bricks), 2) if connected(a, b)]
    changed = True
    while changed:
        changed = False
        for i, j in edges:
            if (i in reached) != (j in reached):
                reached |= {i, j}
                changed = True
    return np.array([i in reached for i in range(len(bricks))])


@pytest.mark.parametrize('seed', range(8))
def test_grounded_bricks_matches_the_upstream_rule(seed):
    rng = np.random.default_rng(seed)
    occ = np.zeros((20, 20, 20), dtype=bool)
    bricks = []
    for _ in range(300):
        h, w = [(2, 4), (4, 2), (1, 2), (2, 1), (1, 1), (2, 2)][rng.integers(6)]
        b = Brick(h, w, int(rng.integers(0, 20 - h + 1)), int(rng.integers(0, 20 - w + 1)), int(rng.integers(0, 7)))
        if not occ[b.slice].any():
            occ[b.slice] = True
            bricks.append(b)
        if len(bricks) >= 60:
            break
    bricks = canonical_order(bricks)
    assert np.array_equal(grounded_bricks(bricks), reference_grounded(bricks))
    assert not grounded_bricks(bricks).all(), 'the random structure should contain floating pieces'


def test_stability_report_methods(asset):
    assert asset.stability['method'] == 'connectivity' and asset.stability['stable']
    assert set(asset.stability['part_ok']) == {1, 2, 3, 4, 5}
    flagged = stability_report(asset.bricks, asset.brick_part, scores_fn=lambda bs: np.where(occupancy(bs), 1.0, 0.0))
    assert flagged['method'] == 'solver' and not flagged['stable'] and not any(flagged['part_ok'].values())


def test_parts_tile_the_skin_and_are_closed(asset):
    assert all(m.is_watertight for m in asset.parts.values())
    assert sum(m.volume for m in asset.parts.values()) == pytest.approx(asset.skin.volume, rel=1e-6)
    assert set(asset.parts) == {1, 2, 3, 4, 5}


def test_initial_brick_parts_are_whole_bricks():
    bricks, _ = table()
    parts = initial_brick_parts(bricks)
    labels = labels_from_bricks(bricks, parts)
    for b, p in zip(bricks, parts):
        assert (labels[b.slice] == p).all() and p > 0


def same_asset(a, b):
    assert a.bricks == b.bricks and a.brick_part == b.brick_part
    assert a.total == b.total and a.mass == b.mass
    assert a.colliders == b.colliders and a.sockets == b.sockets
    assert a.stability['method'] == b.stability['method'] and a.stability['stable'] == b.stability['stable']
    assert a.stability['part_ok'] == b.stability['part_ok']
    assert np.array_equal(a.skin.vertices, b.skin.vertices) and np.array_equal(a.skin.faces, b.skin.faces)
    assert a.parts.keys() == b.parts.keys()
    for p in a.parts:
        assert np.array_equal(a.parts[p].vertices, b.parts[p].vertices) and np.array_equal(a.parts[p].faces, b.parts[p].faces)


@pytest.mark.parametrize('kind', ['retile', 'taller', 'thinner'])
def test_apply_variant_equals_building_the_edited_structure_from_scratch(asset, kind):
    variant = slab_variant(kind)
    edited, report = apply_variant(asset, 5, variant)
    legs = [(b, p) for b, p in zip(asset.bricks, asset.brick_part) if p != 5]
    scratch = build_asset([b for b, _ in legs] + variant, [p for _, p in legs] + [5] * len(variant))
    same_asset(edited, scratch)
    assert report.n_removed == 16 and report.n_added == len(variant) and report.removed_parts == []
    assert 5 in report.changed_parts or kind == 'retile'
    for leg in (1, 2, 3, 4):  # untouched parts keep their mass and colliders exactly
        assert edited.mass[leg] == asset.mass[leg] and edited.colliders[leg] == asset.colliders[leg]


def test_edit_that_leaves_bricks_without_a_path_to_the_ground_is_flagged(asset):
    thinner, _ = apply_variant(asset, 5, slab_variant('thinner'))
    assert not thinner.stability['stable'] and thinner.stability['method'] == 'connectivity'
    assert thinner.stability['part_ok'] == {1: True, 2: True, 3: True, 4: True, 5: False}
    assert len(thinner.stability['unstable_bricks']) == 4  # the strips at y = 2 and y = 4, two bricks each
    taller, _ = apply_variant(asset, 5, slab_variant('taller'))
    assert taller.stability['stable']


def test_variant_changes_mass_as_the_voxels_say(asset):
    taller, _ = apply_variant(asset, 5, slab_variant('taller'))
    thinner, _ = apply_variant(asset, 5, slab_variant('thinner'))
    unit = STUD_M ** 3 * Z * DEFAULT_DENSITY
    assert taller.total.mass_kg == pytest.approx(asset.total.mass_kg + 64 * unit)
    assert thinner.total.mass_kg == pytest.approx(asset.total.mass_kg - 64 * unit)
    assert taller.total.com_m[2] > asset.total.com_m[2] > thinner.total.com_m[2]
    assert taller.n_colliders == 5 and sum(m.volume for m in taller.parts.values()) == pytest.approx(taller.skin.volume, rel=1e-6)


def test_swapping_in_the_same_bricks_changes_nothing(asset):
    same, report = apply_variant(asset, 5, [b for b, p in zip(asset.bricks, asset.brick_part) if p == 5])
    same_asset(same, asset)
    assert report.changed_parts == []


def test_variant_colliding_with_a_kept_brick_is_rejected(asset):
    with pytest.raises(ValueError):
        apply_variant(asset, 5, slab_variant('retile') + [Brick(2, 2, 0, 0, 3)])  # inside leg 1


def test_deleting_a_part(asset):
    edited, report = apply_variant(asset, 5, [])
    assert report.removed_parts == [5] and 5 not in edited.parts and 5 not in edited.mass
    assert edited.total.voxels == 64 and edited.stability['stable']
    assert sum(m.volume for m in edited.parts.values()) == pytest.approx(edited.skin.volume, rel=1e-6)


def test_removing_a_leg_flags_exactly_the_slab_bricks_that_only_it_carried(asset):
    edited, _ = apply_variant(asset, 1, [])
    assert 1 not in edited.parts and not edited.stability['stable']
    flagged = {(b.x, b.y, b.z, b.h, b.w) for b in edited.stability['unstable_bricks']}
    # the quadrant above leg 1: two strips of the lower layer and the two upper bricks that bridge them
    assert flagged == {(0, 0, 4, 4, 2), (0, 2, 4, 4, 2), (0, 0, 5, 2, 4), (2, 0, 5, 2, 4)}
    assert edited.stability['part_ok'] == {2: True, 3: True, 4: True, 5: False}


def test_skin_collider_gap_is_small_for_the_default_skin(asset):
    gap = skin_collider_gap(asset.skin, [b for boxes in asset.colliders.values() for b in boxes], n=1500)
    assert gap['gap_max'] < 1.0, gap  # only a sanity bound (catches mis-aligned coordinates); E3b reports the measured values
    sharp = build_asset(*table(), cfg=SkinConfig(tube=0.0))
    gap_sharp = skin_collider_gap(sharp.skin, [b for boxes in sharp.colliders.values() for b in boxes], n=1500)
    assert gap_sharp['gap_max'] <= gap['gap_max'] + 0.05
