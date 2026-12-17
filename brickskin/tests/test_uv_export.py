import numpy as np
import pytest
import trimesh

from brickskin.export_gltf import build_scene, export_asset, top_sockets, unwrap, uv_stats
from brickskin.smooth import SkinConfig, smooth_skin


def slab_labels():
    labels = np.zeros((20, 20, 20), dtype=np.int32)
    labels[2:8, 2:8, 0:2] = 1
    labels[2:4, 2:4, 2:6] = 2
    return labels


def test_unwrap_keeps_triangles_and_geometry_and_fills_the_unit_square():
    labels = slab_labels()
    skin = smooth_skin(labels > 0, SkinConfig()).mesh
    out, uv = unwrap(skin)
    assert len(out.faces) == len(skin.faces) and len(out.vertices) >= len(skin.vertices)
    assert uv.shape == (len(out.vertices), 2) and uv.min() >= -1e-6 and uv.max() <= 1 + 1e-6
    assert out.area == pytest.approx(skin.area, rel=1e-6)  # same surface: only vertices on chart seams are duplicated
    merged = trimesh.Trimesh(out.vertices, out.faces)
    merged.merge_vertices()
    assert merged.is_watertight  # geometrically still closed
    stats = uv_stats(out, uv)
    assert 0.2 < stats['coverage'] <= 1.0 and stats['degenerate_uv_triangles'] == 0


def test_export_with_uv_writes_an_extra_file_with_texcoords(tmp_path):
    labels = slab_labels()
    rep = export_asset(str(tmp_path), 'toy', labels > 0, labels, None, SkinConfig(), uv=True)
    assert any(f.endswith('toy.parts.uv.glb') for f in rep['files']) and any(f.endswith('toy.parts.glb') for f in rep['files'])
    plain = trimesh.load(str(tmp_path / 'toy.parts.glb'))
    textured = trimesh.load(str(tmp_path / 'toy.parts.uv.glb'))
    assert plain.geometry.keys() == textured.geometry.keys()
    for key, g in textured.geometry.items():
        assert g.visual.uv is not None and len(g.visual.uv) == len(g.vertices)
        assert len(g.faces) == len(plain.geometry[key].faces)
        assert plain.geometry[key].visual.uv is None
