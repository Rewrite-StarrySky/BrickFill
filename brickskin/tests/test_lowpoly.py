import numpy as np
import pytest

from brickskin.carve import carve_parts
from brickskin.lod import decimate
from brickskin.lowpoly import assembled_is_closed, flat_shaded, lowpoly_parts, segment_skin
from brickskin.smooth import SkinConfig, smooth_skin


def toy():
    labels = np.zeros((20, 20, 20), dtype=np.int32)
    labels[2:12, 2:12, 0:2] = 1
    labels[3:6, 3:6, 2:10] = 2
    labels[8:11, 8:11, 2:10] = 3
    labels[2:12, 2:12, 10:12] = 4
    return labels, smooth_skin(labels > 0, SkinConfig()).mesh


@pytest.mark.parametrize('budget', [600, 1500, 4000])
def test_total_triangles_land_near_the_budget_and_parts_stay_closed_and_tiling(budget):
    labels, skin = toy()
    low = lowpoly_parts(skin, labels, budget)
    assert abs(low.triangles - budget) <= 0.3 * budget, (low.triangles, budget)
    assert low.closed and low.tiling_error < 1e-6
    assert set(low.parts) == {1, 2, 3, 4}


def test_a_budget_above_the_full_skin_returns_the_full_resolution_parts():
    labels, skin = toy()
    low = lowpoly_parts(skin, labels, 10 * len(skin.faces))
    assert low.closed and low.triangles >= len(skin.faces)


def test_flat_shading_keeps_triangles_and_area_but_unshares_vertices():
    labels, skin = toy()
    low = lowpoly_parts(skin, labels, 800)
    m = next(iter(low.parts.values()))
    f = flat_shaded(m)
    assert len(f.faces) == len(m.faces) and len(f.vertices) == 3 * len(m.faces)
    assert f.area == pytest.approx(m.area, rel=1e-9)


def test_segmented_skin_is_exactly_the_skin_split_by_part_and_reaches_small_budgets():
    labels, skin = toy()
    for budget in (300, 600, 1200):
        low = decimate(skin, budget)
        solids = carve_parts(low, labels)
        parts = segment_skin(low, solids)
        assert sum(len(m.faces) for m in parts.values()) == len(low.faces)  # nothing split, nothing duplicated: the total is the budget
        assert sum(m.area for m in parts.values()) == pytest.approx(low.area, rel=1e-9)
        assert assembled_is_closed(parts)
        assert not any(m.is_watertight for m in parts.values())  # each piece alone is open at its interfaces
        assert len(parts) >= 3
