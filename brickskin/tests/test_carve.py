import numpy as np
import pytest

from brickskin.carve import carve_parts, label_cavities
from brickskin.smooth import SkinConfig, smooth_skin


def hollow_box():
    """A 8x8x8 shell with 1-voxel walls (enclosed 6x6x6 cavity), cut into a lower part (1) and an upper part (2)."""
    occ = np.zeros((20, 20, 20), dtype=bool)
    occ[2:10, 2:10, 0:8] = True
    occ[3:9, 3:9, 1:7] = False
    labels = np.zeros(occ.shape, dtype=np.int32)
    labels[occ] = 1
    labels[:, :, 4:] = np.where(occ[:, :, 4:], 2, 0)
    return occ, labels


def test_label_cavities_gives_every_enclosed_voxel_a_nearby_part():
    occ, labels = hollow_box()
    filled = label_cavities(labels)
    cavity = np.zeros(occ.shape, dtype=bool)
    cavity[3:9, 3:9, 1:7] = True
    assert (filled[cavity] > 0).all() and (filled[~cavity] == labels[~cavity]).all()
    assert set(np.unique(filled[cavity])) == {1, 2}
    assert (filled[cavity & (np.arange(20)[None, None, :] <= 2)] == 1).all()  # low cavity voxels follow the lower part
    assert (filled[cavity & (np.arange(20)[None, None, :] >= 5)] == 2).all()


def test_open_cavities_are_left_alone():
    occ, labels = hollow_box()
    labels[5, 5, 7] = 0  # a hole in the lid: the inside is connected to the outside now
    labels[5, 5, 7] = 0
    assert np.array_equal(label_cavities(labels), labels)


def test_a_hollow_body_is_shared_by_its_parts_not_handed_to_the_last_one():
    occ, labels = hollow_box()
    skin = smooth_skin(occ, SkinConfig(remove_cavities=True)).mesh
    parts = carve_parts(skin, labels)
    v1, v2 = parts[1].volume, parts[2].volume
    assert v1 + v2 == pytest.approx(skin.volume, rel=1e-6)
    assert 0.9 < v1 / v2 < 1.1, (v1, v2)  # symmetric cut through a symmetric box (leftover-to-last-part gave 0.79)
    assert all(p.is_watertight for p in parts.values())
