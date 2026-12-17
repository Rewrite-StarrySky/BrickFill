import numpy as np
from scipy import ndimage as ndi

from brickskin.coarse import coarsen_parts
from brickskin.parts import part_infos


def grid():
    return np.zeros((20, 20, 20), dtype=np.int32)


def chair_with_patchy_back():
    labels = grid()
    for i, (x, y) in enumerate([(2, 2), (8, 2), (2, 8), (8, 8)], start=1):
        labels[x:x + 2, y:y + 2, 0:4] = i  # four legs
    labels[2:10, 2:10, 4:6] = 5  # seat
    labels[2:10, 8:10, 6:9] = 6  # the back plate, cut into irregular pieces
    labels[2:10, 8:10, 9:12] = 7
    labels[2:5, 8:10, 9:10] = 8  # small fragments of the back (a few voxels each)
    labels[6:8, 8:10, 7:9] = 9
    return labels


def test_patches_of_the_back_are_merged_and_the_primitives_stay():
    fine = chair_with_patchy_back()
    coarse = coarsen_parts(fine)
    assert len(part_infos(coarse)) < len(part_infos(fine))
    for leg in (1, 2, 3, 4):  # each leg is still its own part
        voxels = coarse[fine == leg]
        assert len(set(voxels.tolist())) == 1
    assert len({coarse[fine == l].flat[0] for l in (1, 2, 3, 4, 5)}) == 5  # four legs and the seat are five different parts
    back_labels = {int(v) for l in (6, 7, 8, 9) for v in np.unique(coarse[fine == l])}
    assert len(back_labels) == 1  # all pieces of the back became one part


def test_every_coarse_part_is_face_connected_and_voxels_are_preserved():
    fine = chair_with_patchy_back()
    coarse = coarsen_parts(fine)
    assert np.array_equal(coarse > 0, fine > 0)
    for p in part_infos(coarse):
        assert ndi.label(coarse == p.label)[1] == 1


def test_single_part_and_empty_inputs_are_returned_unchanged():
    labels = grid()
    labels[4:9, 4:9, 0:5] = 1
    assert np.array_equal(coarsen_parts(labels), labels)
    assert not coarsen_parts(grid()).any()


def test_irregular_blobs_collapse_into_few_parts():
    rng = np.random.default_rng(0)
    labels = grid()
    block = np.zeros((20, 20, 20), dtype=bool)
    block[3:13, 3:13, 0:10] = True
    seeds = np.stack([rng.integers(3, 13, 30), rng.integers(3, 13, 30), rng.integers(0, 10, 30)], axis=1)
    idx = np.argwhere(block)
    nearest = ((idx[:, None, :] - seeds[None]) ** 2).sum(-1).argmin(1)  # a Voronoi partition: connected, irregular cells
    labels[tuple(idx.T)] = nearest + 1
    fine = len(part_infos(labels))
    coarse = coarsen_parts(labels)
    assert fine >= 20 and len(part_infos(coarse)) <= 5 and np.array_equal(coarse > 0, labels > 0)
