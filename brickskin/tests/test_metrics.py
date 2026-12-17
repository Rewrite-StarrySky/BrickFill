import numpy as np
import pytest
import trimesh

from brickskin.metrics import (axis_aligned_area_fraction, proxy_metrics, run_lengths, solid_at_voxel_centers,
                               thin_voxels)
from brickskin.smooth import SkinConfig, smooth_skin, voxel_surface_mesh


def blob():
    occ = np.zeros((12, 12, 12), dtype=bool)
    occ[2:9, 3:8, 0:5] = True
    occ[4:6, 4:6, 5:9] = True  # a 2x2 chimney
    occ[1:3, 1:3, 0:3] = True  # an extra block touching the corner
    occ[9:11, 6, 0:4] = True  # a 1-voxel-thick wall: thin along y
    return occ


def test_solid_at_voxel_centers_matches_the_voxels_for_a_blocky_mesh():
    occ = blob()
    inside = solid_at_voxel_centers(voxel_surface_mesh(occ), occ.shape)
    assert (inside == occ).all()


def test_solid_at_voxel_centers_agrees_with_trimesh_contains_on_a_smooth_skin():
    occ = blob()
    mesh = smooth_skin(occ).mesh
    inside = solid_at_voxel_centers(mesh, occ.shape)
    centres = np.argwhere(np.ones(occ.shape, dtype=bool)) + 0.5
    reference = mesh.contains(centres + np.array([1e-5, 1.3e-5, 0.0])).reshape(occ.shape)
    assert (inside == reference).mean() > 0.999


def test_our_skin_keeps_every_voxel_centre_on_its_side():
    occ = blob()
    m = proxy_metrics(smooth_skin(occ).mesh, occ)
    assert m['iou'] > 0.97 and m['miss_rate'] < 0.02 and m['thin_survival'] > 0.98


def test_run_lengths_and_thin_voxels():
    occ = np.zeros((6, 6, 6), dtype=bool)
    occ[1:5, 2, 0:3] = True  # wall: 1 thick along y
    rl = run_lengths(occ)
    assert rl[1][2, 2, 0] == 1 and rl[0][1, 2, 0] == 4 and rl[2][1, 2, 0] == 3
    assert thin_voxels(occ).sum() == occ.sum()


def test_blocky_mesh_is_fully_axis_aligned_and_a_sphere_is_not():
    assert axis_aligned_area_fraction(voxel_surface_mesh(blob())) == pytest.approx(1.0)
    assert axis_aligned_area_fraction(trimesh.creation.icosphere(subdivisions=3)) < 0.2
