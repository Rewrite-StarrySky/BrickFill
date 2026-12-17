"""M1: proxy-consistent smooth skin from a brick occupancy grid.

Recipe (see the project plan, M1):
  1. pad the grid and add `ghost` copies of the z=0 layer below the ground (flat base once clipped);
  2. a signed field phi (+ inside, - outside) is smoothed with a Gaussian, and after every step projected so that
     phi >= +margin at occupied voxel centres and phi <= -margin at empty ones (sign / thin-feature guarantee);
     large planar faces are pinned to exactly +-margin so flat walls stay flat while short stair-steps melt;
  3. phi is upsampled, the iso-level is shifted so that the enclosed volume equals the voxel volume,
     marching cubes extracts the surface, and the mesh is clipped (and capped) at the ground plane z = 0.

Coordinates: voxel (i, j, k) occupies [i, i+1] x [j, j+1] x [k, k+1]; meshes are in "index units" (z is not yet
scaled by `Z_SCALE`).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import trimesh
from scipy import ndimage as ndi
from skimage import measure


@dataclass(frozen=True)
class SkinConfig:
    sigma: float = 0.8  # Gaussian sigma (voxel units)
    margin: float = 0.25  # |phi| >= margin at voxel centres
    iters: int = 60
    upsample: int = 5  # fine-grid factor for marching cubes; ODD, so every voxel centre is a grid sample (exact sign test)
    interp_order: int = 1  # 1 = trilinear (keeps sign consistency exactly), 3 = cubic
    pin_planes: bool = True
    min_plane: int = 3  # smallest side (voxels) of a planar face that gets pinned
    match_volume: bool = True
    max_iso_shift: float = 0.8  # |iso| <= max_iso_shift * margin keeps every voxel centre on its side
    pad: int = 3
    ghost: int = 3
    clip_ground: bool = True
    remove_cavities: bool = True  # drop enclosed internal voids from the exported skin
    method: str = 'gauss_clamp'  # 'gauss_clamp' (blur + clamp of the binary field) | 'sdf_flow' (curvature flow on the SDF)
    flow_dt: float = 0.15  # heat-flow step of 'sdf_flow' (stable for dt <= 1/6)
    protect_thin: bool = True  # 'sdf_flow': large margin only near one-voxel-thick features
    margin_min: float = 0.03  # 'sdf_flow': margin elsewhere
    preserve_volume: bool = True  # 'sdf_flow': keep the enclosed volume equal to the voxel count at every step
    tube: float = 0.3  # smoothing strength: max vertex displacement (voxels) from the marching-cubes surface; 0 = bevelled voxels.
    # tube <= 0.3 never crossed a voxel centre in our tests; 0.45-0.6 gives organic shapes but cuts some corner voxels.
    tube_iters: int = 150  # Laplacian iterations of the tube smoothing


@dataclass
class SkinResult:
    mesh: trimesh.Trimesh
    phi: np.ndarray  # padded coarse field
    iso: float
    info: dict


def pad_with_ghost(occ: np.ndarray, pad: int, ghost: int) -> tuple[np.ndarray, tuple[int, int, int]]:
    """Pads `occ` and copies its z=0 layer `ghost` times below the ground. Returns (padded, offset of voxel (0,0,0))."""
    x, y, z = occ.shape
    big = np.zeros((x + 2 * pad, y + 2 * pad, z + 2 * pad + ghost), dtype=bool)
    zoff = pad + ghost
    big[pad:pad + x, pad:pad + y, zoff:zoff + z] = occ
    for g in range(ghost):
        big[pad:pad + x, pad:pad + y, pad + g] = occ[:, :, 0]
    return big, (pad, pad, zoff)


def planar_pins(occ: np.ndarray, min_plane: int) -> tuple[np.ndarray, np.ndarray]:
    """Voxels whose centre value is pinned: occupied voxels (`pin_in`) and empty neighbours (`pin_out`) on both sides
    of every exposed planar face whose connected patch spans at least `min_plane` voxels in both directions."""
    pin_in = np.zeros_like(occ)
    pin_out = np.zeros_like(occ)
    for axis in range(3):
        o = np.moveaxis(occ, axis, 0)
        in_view = np.moveaxis(pin_in, axis, 0)
        out_view = np.moveaxis(pin_out, axis, 0)
        for d in (1, -1):
            exposed = o & ~np.roll(o, -d, axis=0)  # occupied voxel whose neighbour in direction d is empty
            pins = np.zeros_like(o)
            for k in range(o.shape[0]):
                plane = exposed[k]
                if not plane.any():
                    continue
                labels, _ = ndi.label(plane)
                for idx, box in enumerate(ndi.find_objects(labels), start=1):
                    if min(s.stop - s.start for s in box) >= min_plane:
                        pins[k][box] |= labels[box] == idx
            in_view |= pins
            out_view |= np.roll(pins, d, axis=0)
    return pin_in, pin_out


def signed_distance(occ: np.ndarray) -> np.ndarray:
    """Signed distance (voxel units, + inside) from every voxel centre to the voxel-boundary mid-plane: boundary-adjacent
    centres are +-0.5, so the zero level set of this field is exactly the blocky surface."""
    inside = ndi.distance_transform_edt(occ)
    outside = ndi.distance_transform_edt(~occ)
    return np.where(occ, inside - 0.5, -(outside - 0.5))


def margin_field(occ: np.ndarray, cfg: SkinConfig) -> np.ndarray:
    """Thickness-adaptive margin: the surface must stay `margin` away from the centres of voxels close to a one-voxel-thick
    feature (a wall, a leg), which guarantees that those features keep a thickness of about 2 * margin, and only
    `margin_min` away from all other centres, so that digitised curves can be smoothed into true curves."""
    if not cfg.protect_thin:
        return np.full(occ.shape, cfg.margin)
    # A voxel belongs to a one-voxel-thick feature (wall, leg, fin) when it is one voxel thick along some axis AND every
    # voxel around it touches empty space. Stair-step voxels on the rim of a thick body have deep neighbours, and a
    # two-voxel slab is never one voxel thick along any axis, so neither is protected and both may be smoothed.
    from .metrics import thin_voxels
    depth = ndi.distance_transform_edt(occ)
    thin = thin_voxels(occ) & (ndi.maximum_filter(depth, size=3) <= 1.0 + 1e-9)
    protect = ndi.binary_dilation(thin, structure=ndi.generate_binary_structure(3, 2), iterations=1)
    return np.where(protect, cfg.margin, cfg.margin_min)


def sdf_flow_field(occ: np.ndarray, cfg: SkinConfig) -> np.ndarray:
    """Constrained curvature flow (Whitaker-style): heat flow on the signed distance field, which moves the zero level
    set by its mean curvature, with the surface never allowed to come closer to a voxel centre than `margin_field`."""
    phi = signed_distance(occ)
    m = margin_field(occ, cfg)
    target = float(occ.sum())
    for _ in range(cfg.iters):
        phi = phi + cfg.flow_dt * ndi.laplace(phi, mode='nearest')
        if cfg.preserve_volume:  # constant shift that restores the volume (curvature flow alone shrinks the object)
            phi = phi + _volume_shift(phi, target)
        phi[occ] = np.maximum(phi[occ], m[occ])
        phi[~occ] = np.minimum(phi[~occ], -m[~occ])
    return phi


def _volume_shift(phi: np.ndarray, target: float, bound: float = 0.45) -> float:
    """c such that sum(clip(0.5 + phi + c, 0, 1)) = target: a voxel is filled by the fraction of it lying inside the level
    set (exact for a distance field), so this is the shift that keeps the enclosed volume equal to the voxel count."""
    lo, hi = -bound, bound
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        if np.clip(0.5 + phi + mid, 0.0, 1.0).sum() < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def smooth_field(occ: np.ndarray, cfg: SkinConfig) -> np.ndarray:
    """Constrained smoothing of the signed occupancy field (see module docstring)."""
    if cfg.method == 'sdf_flow':
        return sdf_flow_field(occ, cfg)
    phi = np.where(occ, 1.0, -1.0)
    pins = planar_pins(occ, cfg.min_plane) if cfg.pin_planes else None
    m = cfg.margin
    for _ in range(cfg.iters):
        phi = ndi.gaussian_filter(phi, cfg.sigma, mode='nearest')
        phi[occ] = np.maximum(phi[occ], m)
        phi[~occ] = np.minimum(phi[~occ], -m)
        if pins is not None:
            phi[pins[0]] = m
            phi[pins[1]] = -m
    return phi


def volume_matching_iso(phi_fine: np.ndarray, target_cells: float, ground_idx: int, lo: float, hi: float) -> float:
    """Iso-level t such that the number of fine cells above the ground with phi > t equals `target_cells`."""
    vals = phi_fine[:, :, ground_idx:].ravel()
    k = int(round(target_cells))
    if k <= 0 or k >= vals.size:
        return 0.0
    part = np.partition(vals, vals.size - k)
    iso = 0.5 * (part[vals.size - k] + part[:vals.size - k].max())
    return float(np.clip(iso, lo, hi))


def tube_smooth(mesh: trimesh.Trimesh, tube: np.ndarray, iterations: int, lamb: float = 0.5, nu: float | None = None) -> trimesh.Trimesh:
    """Laplacian smoothing in which every vertex may move at most `tube[i]` away from where it started.

    The bound is what keeps the skin faithful: the surface stays inside a thin tube around the guaranteed
    marching-cubes surface, so it cannot sweep across voxel centres, and `tube` is the strength of the smoothing.
    (Pure Laplacian steps, `nu=None`: Taubin's pass-band barely attenuates stair-steps a few voxels long, and the
    displacement bound already prevents the shrinkage Taubin's second step is designed to undo.)"""
    from scipy import sparse
    n = len(mesh.vertices)
    edges = mesh.edges_unique
    adjacency = sparse.coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n, n))
    adjacency = (adjacency + adjacency.T).tocsr()
    degree = np.asarray(adjacency.sum(axis=1)).ravel()
    laplacian = sparse.diags(1.0 / np.maximum(degree, 1)) @ adjacency  # row-stochastic neighbour average
    v0 = mesh.vertices.copy()
    v = v0.copy()
    for i in range(iterations):
        factor = lamb if (nu is None or i % 2 == 0) else nu
        v = v + factor * (laplacian @ v - v)
        d = v - v0
        norm = np.linalg.norm(d, axis=1)
        over = norm > tube
        if over.any():
            v[over] = v0[over] + d[over] * (tube[over] / norm[over])[:, None]
    return trimesh.Trimesh(v, mesh.faces.copy(), process=False)


def extract_mesh(phi_fine: np.ndarray, iso: float, upsample: int, offset: tuple[int, int, int]) -> trimesh.Trimesh:
    verts, faces, _, _ = measure.marching_cubes(phi_fine, level=iso, method='lewiner', allow_degenerate=False)
    verts = (verts + 0.5) / upsample - np.asarray(offset, dtype=float)  # fine sample j sits at (j + 0.5) / upsample
    mesh = trimesh.Trimesh(verts, faces, process=False)
    if mesh.volume < 0:
        mesh.invert()
    return mesh


def to_manifold(mesh: trimesh.Trimesh):
    """manifold3d.Manifold of a trimesh mesh (check `.status()`: NotManifold for open / pinched meshes)."""
    import manifold3d as m3d
    return m3d.Manifold(m3d.Mesh(vert_properties=np.array(mesh.vertices, dtype=np.float32),
                                 tri_verts=np.array(mesh.faces, dtype=np.uint32)))


def from_manifold(manifold) -> trimesh.Trimesh:
    """Trimesh of a Manifold. `process=False` on purpose: the output is already an indexed closed mesh, and trimesh's
    default vertex merging (1e-8) can fuse nearly coincident vertices of boolean results and pinch the mesh open."""
    out = manifold.to_mesh64()
    return trimesh.Trimesh(np.array(out.vert_properties)[:, :3], np.array(out.tri_verts), process=False)


def is_manifold(mesh: trimesh.Trimesh) -> bool:
    """True if manifold3d accepts the mesh (closed, edge- and vertex-manifold, consistently oriented)."""
    import manifold3d as m3d
    if not len(mesh.faces):
        return False
    manifold = to_manifold(mesh)
    return manifold.status() == m3d.Error.NoError and not manifold.is_empty()


def clip_at_ground(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Keeps z >= 0 and closes the cut with a flat base (exact boolean; the result is manifold by construction)."""
    import manifold3d as m3d
    manifold = to_manifold(mesh)
    if manifold.status() != m3d.Error.NoError:
        raise ValueError(f'Cannot clip a non-manifold mesh ({manifold.status()})')
    return from_manifold(manifold.trim_by_plane((0.0, 0.0, 1.0), 0.0))


def split_cavities(mesh: trimesh.Trimesh) -> tuple[trimesh.Trimesh, int]:
    """Drops enclosed internal voids (inward-facing shells, negative volume). Returns (mesh, number removed).

    Voids are invisible in a game and only cost triangles; mass properties come from the voxels, not from the skin."""
    parts = mesh.split(only_watertight=False)
    solids = [p for p in parts if p.volume > 0]
    if len(solids) == len(parts) or not solids:
        return mesh, 0
    return trimesh.util.concatenate(solids), len(parts) - len(solids)


def mesh_report(mesh: trimesh.Trimesh, n_voxels: int) -> dict:
    parts = mesh.split(only_watertight=False)
    return {
        'n_vertices': int(len(mesh.vertices)),
        'n_faces': int(len(mesh.faces)),
        'watertight': bool(mesh.is_watertight),
        'winding_consistent': bool(mesh.is_winding_consistent),
        'manifold': is_manifold(mesh),
        'n_components': int(sum(p.volume > 0 for p in parts)),
        'n_cavities': int(sum(p.volume <= 0 for p in parts)),
        'euler_number': int(mesh.euler_number),
        'volume': float(mesh.volume),
        'volume_ratio': float(mesh.volume / n_voxels),
    }


def smooth_skin(occ: np.ndarray, cfg: SkinConfig = SkinConfig()) -> SkinResult:
    """Smooth watertight skin of a boolean occupancy grid [x, y, z] (z = 0 is the ground layer)."""
    big, offset = pad_with_ghost(occ, cfg.pad, cfg.ghost)
    phi = smooth_field(big, cfg)
    s = cfg.upsample
    phi_fine = ndi.zoom(phi, s, order=cfg.interp_order, mode='nearest', grid_mode=True)
    iso = 0.0
    if cfg.match_volume:
        bound = cfg.max_iso_shift * cfg.margin
        iso = volume_matching_iso(phi_fine, float(occ.sum()) * s ** 3, offset[2] * s, -bound, bound)
    mesh = extract_mesh(phi_fine, iso, s, offset)
    if cfg.tube > 0 and cfg.tube_iters > 0:
        protect_map = margin_field(big, SkinConfig(margin=1.0, margin_min=0.0)) > 0.5  # thin features: (almost) frozen
        index = np.clip(np.floor(mesh.vertices + np.asarray(offset)).astype(int), 0, np.array(big.shape) - 1)
        tube = np.where(protect_map[index[:, 0], index[:, 1], index[:, 2]], 0.05, cfg.tube)
        mesh = tube_smooth(mesh, tube, cfg.tube_iters)
    if cfg.clip_ground:
        mesh = clip_at_ground(mesh)
    net_volume = float(mesh.volume)  # outer shell minus enclosed voids: the quantity comparable to the voxel count
    n_removed = 0
    if cfg.remove_cavities:
        mesh, n_removed = split_cavities(mesh)
    info = mesh_report(mesh, int(occ.sum()))
    info['cavities_removed'] = n_removed
    info['volume_ratio_exported'] = info['volume_ratio']  # exported solid (voids filled) / voxel count
    info['volume_ratio'] = net_volume / int(occ.sum())  # net volume / voxel count (1.0 = volume preserved)
    return SkinResult(mesh, phi, iso, info)


def voxel_surface_mesh(occ: np.ndarray) -> trimesh.Trimesh:
    """Blocky boundary of a boolean grid (one quad per exposed voxel face). Baseline and visualisation only:
    it is watertight but can be non-manifold where voxels touch along an edge or corner."""
    padded = np.pad(occ, 1)
    quads = []
    for a in range(3):
        b, c = (a + 1) % 3, (a + 2) % 3
        for d in (1, -1):
            exposed = padded & ~np.roll(padded, -d, axis=a)
            idx = np.argwhere(exposed) - 1
            if not len(idx):
                continue
            base = idx.astype(float)
            if d == 1:
                base[:, a] += 1.0
            e_b, e_c = np.zeros(3), np.zeros(3)
            e_b[b], e_c[c] = 1.0, 1.0
            corners = np.stack([base, base + e_b, base + e_b + e_c, base + e_c], axis=1)  # ccw around +axis
            quads.append(corners if d == 1 else corners[:, ::-1])
    quads = np.concatenate(quads)
    verts = quads.reshape(-1, 3)
    faces = np.concatenate([np.arange(len(quads))[:, None] * 4 + np.array(t) for t in ([0, 1, 2], [0, 2, 3])])
    mesh = trimesh.Trimesh(verts, faces, process=True)  # merges duplicate vertices
    return mesh


def naive_gaussian_mc(occ: np.ndarray, sigma: float = 1.0, level: float | None = 0.5, pad: int = 3, ghost: int = 3,
                      clip_ground: bool = True) -> trimesh.Trimesh:
    """Baseline: Gaussian blur of the binary grid + marching cubes (no constraints), same ground handling.

    `level=0.5` is the textbook threshold; if the blurred field never reaches it (thin parts vanish), the returned mesh
    is empty. `level=None` volume-matches the iso-level instead (the fair "tuned" variant)."""
    big, offset = pad_with_ghost(occ, pad, ghost)
    blurred = ndi.gaussian_filter(big.astype(float), sigma, mode='nearest')
    blurred = ndi.zoom(blurred, 4, order=1, mode='nearest', grid_mode=True)
    if level is None:
        level = volume_matching_iso(blurred, float(occ.sum()) * 4 ** 3, offset[2] * 4, 1e-3, 1.0 - 1e-3)
    try:
        mesh = extract_mesh(blurred, level, 4, offset)
    except ValueError:  # surface level outside the data range: the object vanished
        return trimesh.Trimesh()
    return clip_at_ground(mesh) if clip_ground else mesh
