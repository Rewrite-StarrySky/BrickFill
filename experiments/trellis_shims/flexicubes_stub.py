"""Stand-in for TRELLIS's `FlexiCubes` git submodule (not fetched). `install()` registers a module so that
`from .flexicubes.flexicubes import FlexiCubes` inside `trellis.representations.mesh` resolves to `FlexiCubes` below.

Difference to the original, which matters for how the probe meshes may be described: the original places each surface vertex
with learned dual-vertex weights (beta, alpha, gamma); this stand-in runs plain marching cubes (skimage, Lewiner) on the decoder's
SDF grid and then moves every vertex onto the *deformed* grid by interpolating along its edge, so the learned per-corner `deform`
is kept and the learned `weights` are ignored. Same SDF, same resolution, slightly less sharp features. Vertex colours: none."""
import sys
import types

import numpy as np
import torch


class FlexiCubes:
    def __init__(self, device='cuda', *args, **kwargs):
        self.device = device

    def __call__(self, voxelgrid_vertices, scalar_field, cube_idx, resolution, voxelgrid_colors=None, training=False, **kwargs):
        from skimage.measure import marching_cubes
        n = resolution + 1
        sdf = scalar_field.detach().float().reshape(n, n, n).cpu().numpy()
        pos = voxelgrid_vertices.detach().float().reshape(n, n, n, 3).cpu().numpy()
        empty = (torch.zeros(0, 3, device=self.device), torch.zeros(0, 3, dtype=torch.long, device=self.device), None, None)
        if not ((sdf < 0).any() and (sdf > 0).any()):
            return empty
        verts, faces, _, _ = marching_cubes(sdf, level=0.0, gradient_direction='ascent')  # inside < 0, outside > 0
        verts = verts.astype(np.float64)
        base = np.floor(verts + 1e-9)
        frac = verts - base
        axis = frac.argmax(axis=1)
        rows = np.arange(len(verts))
        t = frac[rows, axis]
        i0 = np.clip(base.astype(int), 0, resolution)
        i1 = i0.copy()
        i1[rows, axis] += (t > 1e-9)
        i1 = np.minimum(i1, resolution)
        p0, p1 = pos[i0[:, 0], i0[:, 1], i0[:, 2]], pos[i1[:, 0], i1[:, 1], i1[:, 2]]
        out = p0 + (p1 - p0) * t[:, None]
        faces = faces.astype(np.int64)
        tri = out[faces]
        if np.einsum('ij,ij->i', tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() < 0:  # net volume negative: flip to outward
            faces = faces[:, ::-1].copy()
        return (torch.from_numpy(out).float().to(self.device), torch.from_numpy(faces).to(self.device), None, None)


def install():
    parent = types.ModuleType('trellis.representations.mesh.flexicubes')
    parent.__path__ = []
    module = types.ModuleType('trellis.representations.mesh.flexicubes.flexicubes')
    module.FlexiCubes = FlexiCubes
    parent.flexicubes = module
    sys.modules[parent.__name__] = parent
    sys.modules[module.__name__] = module
