import numpy as np
import pytest

from brickskin.smooth import (SkinConfig, naive_gaussian_mc, pad_with_ghost, planar_pins, smooth_field, smooth_skin,
                              voxel_surface_mesh)


def grid(shape=(10, 10, 10)):
    return np.zeros(shape, dtype=bool)


def wall():
    occ = grid()
    occ[2:8, 4, 0:4] = True  # a 1-voxel-thick wall: the classic casualty of naive smoothing
    return occ


def cube(n=4):
    occ = grid()
    occ[2:2 + n, 2:2 + n, 0:n] = True
    return occ


def l_shape():
    occ = grid()
    occ[1:7, 1:3, 0:2] = True
    occ[1:3, 1:7, 0:2] = True
    occ[1:3, 1:3, 2:6] = True
    return occ


@pytest.mark.parametrize('make', [wall, cube, l_shape])
def test_skin_is_closed_manifold_single_solid(make):
    occ = make()
    res = smooth_skin(occ)
    assert res.info['watertight'] and res.info['manifold'] and res.info['winding_consistent']
    assert res.info['n_components'] == 1
    assert res.mesh.vertices[:, 2].min() == pytest.approx(0.0, abs=1e-6)  # flat base on the ground plane


@pytest.mark.parametrize('make', [wall, cube, l_shape])
def test_field_keeps_voxel_centre_signs_with_margin(make):
    """Invariant I1: phi >= +margin at occupied voxel centres and <= -margin at empty ones."""
    cfg = SkinConfig()
    big, _ = pad_with_ghost(make(), cfg.pad, cfg.ghost)
    phi = smooth_field(big, cfg)
    assert phi[big].min() >= cfg.margin - 1e-9
    assert phi[~big].max() <= -cfg.margin + 1e-9


def test_thin_wall_survives_while_naive_smoothing_erodes_it():
    occ = wall()
    ours = smooth_skin(occ)
    assert ours.info['volume_ratio'] > 0.8
    thickness = np.ptp(ours.mesh.vertices[:, 1])
    assert thickness >= 0.5  # I3: a 1-voxel wall keeps at least 2 * margin of thickness
    naive = naive_gaussian_mc(occ, sigma=1.0, level=0.5)
    naive_volume = naive.volume if len(naive.faces) else 0.0
    assert naive_volume < 0.5 * ours.mesh.volume  # the textbook baseline loses more than half of the wall


def _top_face_range(tube: float, n: int = 5) -> float:
    res = smooth_skin(cube(n), SkinConfig(tube=tube))
    v = res.mesh.vertices
    interior = (v[:, 2] > n - 0.3) & (np.abs(v[:, 0] - (2 + n / 2)) < 1.0) & (np.abs(v[:, 1] - (2 + n / 2)) < 1.0)
    assert interior.any()
    return float(np.ptp(v[interior, 2]))


def test_large_flat_faces_stay_flat():
    assert _top_face_range(tube=0.0) < 0.02  # bevelled-voxel skin: the interior of a large face is exactly flat
    assert _top_face_range(tube=0.3) < 0.12  # tube smoothing may bow a 5-voxel face slightly, never by more than ~2%


def test_planar_pins_ignore_small_patches():
    big, _ = pad_with_ghost(wall(), 3, 3)
    pin_in, _ = planar_pins(big, min_plane=3)
    assert pin_in.sum() > 0  # the big side faces of the wall are pinned
    single = np.zeros((8, 8, 8), dtype=bool)
    single[3, 3, 3] = True
    assert planar_pins(single, min_plane=3)[0].sum() == 0  # a lone voxel has no planar face of size >= 3


def test_voxel_surface_mesh_of_a_single_voxel():
    occ = np.zeros((3, 3, 3), dtype=bool)
    occ[1, 1, 1] = True
    mesh = voxel_surface_mesh(occ)
    assert len(mesh.faces) == 12 and len(mesh.vertices) == 8
    assert mesh.volume == pytest.approx(1.0) and mesh.is_watertight
