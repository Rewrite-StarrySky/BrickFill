import numpy as np

from brickskin.roles import part_roles


def grid():
    return np.zeros((20, 20, 20), dtype=np.int32)


def chair():
    labels = grid()
    for i, (x, y) in enumerate([(2, 2), (8, 2), (2, 8), (8, 8)], start=1):
        labels[x:x + 2, y:y + 2, 0:4] = i  # four legs
    labels[2:10, 2:10, 4:6] = 5  # seat
    labels[2:10, 8:10, 6:12] = 6  # back plate on the rear edge
    return labels


def test_chair_has_legs_seat_and_back():
    roles = part_roles(chair())
    assert [roles[i] for i in (1, 2, 3, 4)] == ['leg'] * 4 and roles[5] == 'seat' and roles[6] == 'back'


def test_table_top_is_a_top_not_a_seat():
    labels = chair()
    labels[labels == 6] = 0
    roles = part_roles(labels)
    assert roles[5] == 'top' and [roles[i] for i in (1, 2, 3, 4)] == ['leg'] * 4


def test_sofa_has_base_back_and_arms():
    labels = grid()
    labels[2:16, 2:10, 0:3] = 1  # base on the ground
    labels[2:16, 8:10, 3:9] = 2  # back
    labels[2:4, 2:8, 3:7] = 3  # left arm
    labels[14:16, 2:8, 3:7] = 4  # right arm
    roles = part_roles(labels)
    assert roles[1] == 'base' and roles[2] == 'back' and roles[3] == 'arm' and roles[4] == 'arm'


def test_a_lone_block_stays_a_generic_part():
    labels = grid()
    labels[4:9, 4:9, 0:5] = 1
    assert part_roles(labels) == {1: 'part'}


def test_empty_labels():
    assert part_roles(grid()) == {}


def test_armchair_back_is_the_tallest_plate_and_the_side_plates_are_arms():
    labels = chair()
    labels[2:4, 3:8, 6:10] = 7  # left arm, lower than the back
    labels[8:10, 3:8, 6:10] = 8  # right arm
    roles = part_roles(labels)
    assert roles[5] == 'seat' and roles[6] == 'back' and roles[7] == 'arm' and roles[8] == 'arm'
