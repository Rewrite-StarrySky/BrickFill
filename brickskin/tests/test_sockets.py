import numpy as np
import pytest

from brickskin.export_gltf import top_sockets


def grid():
    return np.zeros((20, 20, 20), dtype=np.int32)


def cell_of(socket):
    return int(socket.position[0]), int(socket.position[1]), int(socket.position[2]) - 1


def test_socket_of_a_slab_is_its_top_centre():
    labels = grid()
    labels[2:8, 3:9, 4:6] = 1
    (s,) = top_sockets(labels)
    assert s.position == (5.0, 6.0, 6.0) and s.normal == (0.0, 0.0, 1.0) and s.headroom == 14


@pytest.mark.parametrize('shape', ['L', 'U'])
def test_socket_of_a_non_convex_part_lies_on_its_own_top_face(shape):
    labels = grid()
    if shape == 'L':
        labels[2:10, 2:4, 0:2] = 1
        labels[2:4, 2:10, 0:2] = 1
    else:
        labels[2:4, 2:12, 0:2] = 1
        labels[8:10, 2:12, 0:2] = 1
        labels[2:10, 2:4, 0:2] = 1
    (s,) = top_sockets(labels)
    x, y, z = cell_of(s)
    assert labels[x, y, z] == 1 and labels[x, y, z + 1] == 0


def test_socket_uses_the_largest_patch_on_the_highest_qualifying_layer():
    labels = grid()
    labels[0:10, 0:10, 0:3] = 1  # base slab, top at layer 2
    labels[0:1, 0:2, 3] = 1  # a 2-cell nub on top (too small)
    (s,) = top_sockets(labels)
    assert s.position[2] == 3.0  # the slab top (layer 2 -> z 3), not the nub
    x, y, z = cell_of(s)
    assert labels[x, y, z] == 1 and labels[x, y, z + 1] == 0


def test_two_separate_patches_pick_the_larger_one():
    labels = grid()
    labels[0:2, 0:2, 0:3] = 1
    labels[5:11, 5:11, 0:3] = 1
    labels[2:5, 0:2, 0:1] = 1  # connects them low down
    labels[0:11, 2:5, 0:1] = 1
    (s,) = top_sockets(labels)
    assert 5 <= s.position[0] <= 11 and 5 <= s.position[1] <= 11


def test_part_with_a_roof_above_still_gets_a_socket_with_small_headroom():
    labels = grid()
    labels[0:6, 0:6, 0:2] = 1
    labels[0:6, 0:6, 4:6] = 2  # roof two layers above
    sockets = {s.part: s for s in top_sockets(labels)}
    assert sockets[1].headroom == 2 and sockets[2].headroom == 14


def test_tiny_parts_get_no_socket():
    labels = grid()
    labels[0:1, 0:2, 0:1] = 1
    assert top_sockets(labels) == []


def test_socket_never_sits_on_a_corner_shared_with_cells_outside_the_patch():
    labels = grid()
    labels[2:8, 2:8, 0:2] = 1
    labels[5:8, 5:8, 2:4] = 1  # a tower covering one corner of the slab top: the exposed patch is an L-shaped ring
    (s,) = top_sockets(labels)
    x, y, z = s.position
    cells = {(i, j) for i in (int(np.floor(x - .5 + 1e-9)), int(np.floor(x + .5 - 1e-9))) for j in (int(np.floor(y - .5 + 1e-9)), int(np.floor(y + .5 - 1e-9)))}
    assert z == 4.0 or all(labels[i, j, int(z) - 1] == 1 and labels[i, j, int(z)] == 0 for i, j in cells)


def test_faces_inside_an_enclosed_cavity_get_no_socket():
    labels = grid()
    labels[2:10, 2:10, 0:1] = 1  # floor slab
    labels[2:10, 2:10, 5:6] = 2  # lid, four layers above: the floor's top faces look at a sealed cavity
    for x, y in ((2, 2), (9, 2), (2, 9), (9, 9)):
        labels[x, y, 1:5] = 2  # corner posts
    labels[2:10, 2:4, 1:5] = 2  # four walls
    labels[2:10, 8:10, 1:5] = 2
    labels[2:4, 2:10, 1:5] = 2
    labels[8:10, 2:10, 1:5] = 2
    sockets = {s.part: s for s in top_sockets(labels)}
    assert 1 not in sockets and 2 in sockets


def test_headroom_is_the_minimum_over_the_cells_under_the_socket():
    labels = grid()
    labels[2:8, 2:8, 0:2] = 1  # slab; its socket sits on the corner shared by four cells at (5, 5)
    labels[4, 4, 6] = 2  # a small block floating (in the label grid) above one of the four cells, 4 layers up
    sockets = {s.part: s for s in top_sockets(labels)}
    assert sockets[1].position[:2] == (5.0, 5.0) and sockets[1].headroom == 4
