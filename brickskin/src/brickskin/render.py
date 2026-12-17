"""Tiny dependency-light mesh renderer (matplotlib painter's algorithm) for sanity checks and figure drafts.

Meshes are in index units with z up; `zscale` stretches z (brick height / stud pitch = 1.2). Camera: orthographic,
azimuth about z, elevation above the horizon; light comes from the upper left of the camera.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import trimesh  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402

from .bricks import Z_SCALE  # noqa: E402

_LIGHT = np.array([-0.4, 0.6, -0.7])  # (right, up, forward); forward points away from the camera
_LIGHT = _LIGHT / np.linalg.norm(_LIGHT)


@dataclass
class Cell:
    title: str
    mesh: trimesh.Trimesh
    smooth: bool = True  # smooth (vertex-normal) shading; False = flat shading, for blocky meshes
    color: tuple[float, float, float] = field(default=(0.55, 0.68, 0.88))
    face_colors: np.ndarray | None = None  # optional per-face RGB in [0, 1], overrides `color`


def _camera(azim: float, elev: float):
    az, el = np.radians(azim), np.radians(elev)
    rz = np.array([[np.cos(az), -np.sin(az), 0.0], [np.sin(az), np.cos(az), 0.0], [0.0, 0.0, 1.0]])
    c, s = np.cos(el), np.sin(el)
    return rz, np.array([1.0, 0.0, 0.0]), np.array([0.0, s, c]), np.array([0.0, c, -s])  # rot, right, up, forward


def _project(points: np.ndarray, azim: float, elev: float, zscale: float):
    rz, right, up, fwd = _camera(azim, elev)
    p = (points * np.array([1.0, 1.0, zscale])) @ rz.T
    return np.stack([p @ right, p @ up], axis=-1), p @ fwd


def _shade(mesh: trimesh.Trimesh, smooth: bool, azim: float, elev: float, zscale: float) -> tuple[np.ndarray, np.ndarray]:
    """Per-face intensity in [0, 1] and a back-face mask."""
    rz, right, up, fwd = _camera(azim, elev)
    if smooth:
        n = mesh.vertex_normals[mesh.faces].mean(axis=1)
    else:
        n = mesh.face_normals.copy()
    n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    n = n / np.array([1.0, 1.0, zscale])  # normals transform with the inverse scale
    n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    nc = (n @ rz.T) @ np.stack([right, up, fwd], axis=1)
    intensity = 0.38 + 0.62 * np.clip(nc @ _LIGHT, 0.0, 1.0)
    return intensity, nc[:, 2] > 0.02  # normal pointing away from the camera


def render_rows(rows: list[list[Cell]], path: str, *, size: int = 340, azim: float = 35.0, elev: float = 25.0,
                zscale: float = Z_SCALE, background: str = 'white') -> None:
    """Renders rows of cells to one PNG; the cells of a row share the framing (computed from the union of its meshes)."""
    nrows, ncols = len(rows), max(len(r) for r in rows)
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * size / 100, nrows * size / 100), dpi=100, squeeze=False)
    fig.patch.set_facecolor(background)
    for r, row in enumerate(rows):
        pts = np.concatenate([_project(c.mesh.vertices, azim, elev, zscale)[0] for c in row])
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        center, half = (lo + hi) / 2, max(hi - lo) / 2 * 1.08
        for c_idx in range(ncols):
            ax = axes[r][c_idx]
            ax.axis('off')
            if c_idx >= len(row):
                continue
            cell = row[c_idx]
            xy, depth = _project(cell.mesh.vertices, azim, elev, zscale)
            faces = cell.mesh.faces
            intensity, back = _shade(cell.mesh, cell.smooth, azim, elev, zscale)
            keep = ~back
            order = np.argsort(-depth[faces].mean(axis=1)[keep])  # far to near
            polys = xy[faces][keep][order]
            base = np.asarray(cell.color)[None, :] if cell.face_colors is None else cell.face_colors[keep][order]
            colors = np.clip(base * intensity[keep][order, None], 0, 1)
            ax.add_collection(PolyCollection(polys, facecolors=colors, edgecolors=colors, linewidths=0.25))
            ax.set_xlim(center[0] - half, center[0] + half)
            ax.set_ylim(center[1] - half, center[1] + half)
            ax.set_aspect('equal')
            ax.set_title(cell.title, fontsize=9)
    fig.tight_layout(pad=0.4)
    fig.savefig(path, facecolor=background)
    plt.close(fig)
