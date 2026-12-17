"""Exports a part-structured asset: `<name>.parts.glb` (hierarchy of closed part meshes + socket empties + PBR material
slots), `<name>.baked.glb` (the whole skin as one mesh) and `<name>.meta.json`.

glTF is Y-up: (x, y, z) in our z-up index space becomes (x, z * Z_SCALE, -y) * `stud_m` metres (default 5 cm per stud).
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass

import numpy as np
import trimesh
from scipy import ndimage as ndi
from trimesh.visual.material import PBRMaterial

from .bricks import Brick, Z_SCALE
from .carve import carve_parts, label_cavities
from .lod import decimate
from .parts import part_infos
from .roles import part_roles
from .smooth import SkinConfig, smooth_skin

PALETTE = [(0.90, 0.62, 0.00), (0.34, 0.71, 0.91), (0.00, 0.62, 0.45), (0.94, 0.89, 0.26), (0.00, 0.45, 0.70),
           (0.84, 0.37, 0.00), (0.80, 0.47, 0.65), (0.55, 0.55, 0.55), (0.55, 0.80, 0.35), (0.70, 0.30, 0.30),
           (0.35, 0.35, 0.80), (0.85, 0.75, 0.55)]


@dataclass(frozen=True)
class Socket:
    name: str
    part: int
    position: tuple[float, float, float]  # index units, z-up; always on an exposed top face of the part
    normal: tuple[float, float, float]
    headroom: int = 0  # free voxel layers above the socket up to the next occupied voxel (or the grid top)


def _unit_square_inside(patch: np.ndarray, centre: np.ndarray) -> bool:
    """All cells touched by the unit square centred at `centre` belong to `patch`."""
    lo = np.floor(centre - 0.5 + 1e-9).astype(int)
    hi = np.floor(centre + 0.5 - 1e-9).astype(int)
    if (lo < 0).any() or (hi >= np.array(patch.shape)).any():
        return False
    return bool(patch[lo[0]:hi[0] + 1, lo[1]:hi[1] + 1].all())


def top_sockets(labels: np.ndarray, min_area: int = 4) -> list[Socket]:
    """One placement point per part: the centre of the largest exposed top patch (face-connected cells with a free voxel above that is not inside an enclosed cavity)
    on the highest layer that has one of at least `min_area` cells. When the centroid is not surrounded by the patch (L, U, ring
    shapes, notches), the centre of the patch cell nearest to it is used, so the socket always sits inside the part's own top face."""
    sockets = []
    occupied = label_cavities(labels) > 0  # the skin fills enclosed cavities: a face inside one is not reachable from outside
    depth = labels.shape[2]
    for info in part_infos(labels):
        mask = labels == info.label
        above_free = np.ones_like(mask)
        above_free[:, :, :-1] = ~occupied[:, :, 1:]
        top = mask & above_free
        found = None
        for z in range(depth - 1, -1, -1):
            if top[:, :, z].sum() < min_area:
                continue
            comp, _ = ndi.label(top[:, :, z])
            sizes = np.bincount(comp.ravel())[1:]
            k = int(sizes.argmax()) + 1
            if sizes[k - 1] >= min_area:
                found = (z, comp == k)
                break
        if found is None:
            continue
        z, patch = found
        cells = np.argwhere(patch)
        centre = cells.mean(axis=0) + 0.5
        if not _unit_square_inside(patch, centre):  # off the patch, or on a corner shared with cells that are not part of it
            nearest = cells[np.argmin(((cells + 0.5 - centre) ** 2).sum(axis=1))]
            centre = nearest + 0.5
        lo = np.floor(centre - 0.5 + 1e-9).astype(int)
        hi = np.floor(centre + 0.5 - 1e-9).astype(int)
        headroom = depth  # conservative: the smallest free height over the cells the socket's unit square touches
        for x in range(lo[0], hi[0] + 1):
            for y in range(lo[1], hi[1] + 1):
                free = 0
                while z + 1 + free < depth and not occupied[x, y, z + 1 + free]:
                    free += 1
                headroom = min(headroom, free)
        sockets.append(Socket(f'socket_part_{info.label:02d}_top', info.label, (float(centre[0]), float(centre[1]), float(z + 1)),
                              (0.0, 0.0, 1.0), headroom))
    return sockets


def to_gltf_space(points: np.ndarray, stud_m: float, z_scale: float = Z_SCALE) -> np.ndarray:
    p = np.asarray(points, dtype=float)
    return np.stack([p[..., 0], p[..., 2] * z_scale, -p[..., 1]], axis=-1) * stud_m


def _gltf_mesh(mesh: trimesh.Trimesh, stud_m: float) -> trimesh.Trimesh:
    return trimesh.Trimesh(to_gltf_space(mesh.vertices, stud_m), mesh.faces.copy(), process=False)


def unwrap(mesh: trimesh.Trimesh) -> tuple[trimesh.Trimesh, np.ndarray]:
    """UV0 with xatlas: charts are packed into the unit square; vertices on chart seams are duplicated (as every game asset with UVs
    does), so the unwrapped mesh has more vertices than the input but exactly its triangles and its geometry."""
    import xatlas
    vmapping, indices, uvs = xatlas.parametrize(np.asarray(mesh.vertices, dtype=np.float32), np.asarray(mesh.faces, dtype=np.uint32))
    out = trimesh.Trimesh(np.asarray(mesh.vertices)[vmapping], indices.astype(np.int64), process=False)
    return out, np.asarray(uvs, dtype=np.float64)


def uv_stats(mesh: trimesh.Trimesh, uv: np.ndarray) -> dict:
    """Packing and distortion of a UV layout: `coverage` = fraction of the unit square covered by triangles; `texel_cv` = coefficient
    of variation of the 3D-area / UV-area ratio over triangles (0 = perfectly uniform texel density)."""
    f = mesh.faces
    a3 = mesh.area_faces
    t = uv[f]
    a2 = 0.5 * np.abs((t[:, 1, 0] - t[:, 0, 0]) * (t[:, 2, 1] - t[:, 0, 1]) - (t[:, 2, 0] - t[:, 0, 0]) * (t[:, 1, 1] - t[:, 0, 1]))
    ok = a2 > 1e-12
    ratio = a3[ok] / a2[ok]
    return {'coverage': float(a2.sum()), 'texel_cv': float(ratio.std() / ratio.mean()), 'degenerate_uv_triangles': int((~ok).sum())}


def _material(name: str, color) -> PBRMaterial:
    return PBRMaterial(name=name, baseColorFactor=[*color, 1.0], metallicFactor=0.0, roughnessFactor=0.8)


def node_name(label: int, role: str | None) -> str:
    """`part_03` for a generic part, `part_03_leg` when a role tag applies (the label keeps names unique and stable)."""
    return f'part_{label:02d}' + (f'_{role}' if role and role != 'part' else '')


def build_scene(name: str, parts: dict[int, trimesh.Trimesh], sockets: list[Socket], stud_m: float = 0.05,
                roles: dict[int, str] | None = None, uv: bool = False) -> trimesh.Scene:
    """`uv=True` unwraps every part (xatlas) and writes TEXCOORD_0; the plain version has none and relies on the flat material colour."""
    scene = trimesh.Scene()
    scene.graph.update(frame_to=name, frame_from=scene.graph.base_frame, matrix=np.eye(4))
    for label, mesh in parts.items():
        coords = None
        if uv:
            mesh, coords = unwrap(mesh)
        m = _gltf_mesh(mesh, stud_m)
        material = _material(f'mat_part_{label:02d}', PALETTE[(label - 1) % len(PALETTE)])
        m.visual = trimesh.visual.TextureVisuals(uv=coords, material=material)
        nm = node_name(label, (roles or {}).get(label))
        scene.add_geometry(m, node_name=nm, geom_name=nm, parent_node_name=name)
    for s in sockets:
        matrix = np.eye(4)
        matrix[:3, 3] = to_gltf_space(np.array(s.position), stud_m)
        scene.graph.update(frame_to=s.name, frame_from=name, matrix=matrix)
    return scene


def export_asset(out_dir: str, name: str, occ: np.ndarray, labels: np.ndarray, bricks: list[Brick] | None = None,
                 cfg: SkinConfig = SkinConfig(), stud_m: float = 0.05, lods: tuple[int, ...] = (), uv: bool = False) -> dict:
    """Writes the three files (plus `<name>.parts.uv.glb` with UV0 when `uv`, plus one `<name>.parts.lod<N>.glb` per entry of `lods`, N = target triangles of the whole
    skin; the parts of a LOD are carved from the decimated skin so their seams stay planar) and returns a report."""
    os.makedirs(out_dir, exist_ok=True)
    skin = smooth_skin(occ, cfg)
    parts = carve_parts(skin.mesh, labels)
    sockets = top_sockets(labels)
    roles = part_roles(labels)

    scene = build_scene(name, parts, sockets, stud_m, roles)
    parts_path = os.path.join(out_dir, f'{name}.parts.glb')
    baked_path = os.path.join(out_dir, f'{name}.baked.glb')
    scene.export(parts_path)
    uv_files, uv_report = [], {}
    if uv:
        uv_path = os.path.join(out_dir, f'{name}.parts.uv.glb')
        build_scene(name, parts, sockets, stud_m, roles, uv=True).export(uv_path)
        uv_files = [uv_path]
        for label, mesh in parts.items():
            unwrapped, coords = unwrap(mesh)
            uv_report[label] = uv_stats(unwrapped, coords)
    baked = trimesh.Scene(_gltf_mesh(skin.mesh, stud_m))
    baked.export(baked_path)
    lod_files = []
    for target in lods:
        low = decimate(skin.mesh, target)
        low_parts = carve_parts(low, labels)
        path = os.path.join(out_dir, f'{name}.parts.lod{target}.glb')
        build_scene(name, low_parts, sockets, stud_m, roles).export(path)
        lod_files.append({'target': target, 'triangles': int(sum(len(m.faces) for m in low_parts.values())), 'path': path,
                          'all_parts_closed': all(m.is_watertight for m in low_parts.values())})

    brick_part = None
    if bricks is not None:
        brick_part = [int(np.bincount(labels[b.slice].ravel()).argmax()) for b in bricks]
    infos = {p.label: p for p in part_infos(labels)}
    meta = {
        'name': name, 'units': 'metres', 'stud_m': stud_m, 'z_scale': Z_SCALE, 'up_axis': 'Y',
        'parts': [{'node': node_name(l, roles.get(l)), 'role': roles.get(l, 'part'), 'voxels': infos[l].volume, 'bbox_lo': infos[l].lo, 'bbox_hi': infos[l].hi,
                   'on_ground': infos[l].on_ground, 'skin_volume': float(m.volume), 'closed': bool(m.is_watertight),
                   'triangles': int(len(m.faces)), **({'uv': uv_report[l]} if uv else {})} for l, m in parts.items()],
        'sockets': [asdict(s) for s in sockets],
        'brick_part': brick_part,
    }
    with open(os.path.join(out_dir, f'{name}.meta.json'), 'w') as f:
        json.dump(meta, f, indent=1)

    total = sum(m.volume for m in parts.values())
    return {
        'parts': len(parts), 'sockets': len(sockets), 'all_parts_closed': all(m.is_watertight for m in parts.values()),
        'tiling_error': abs(total - skin.mesh.volume) / skin.mesh.volume,
        'triangles_parts': int(sum(len(m.faces) for m in parts.values())), 'triangles_baked': int(len(skin.mesh.faces)),
        'files': [parts_path, baked_path, os.path.join(out_dir, f'{name}.meta.json'), *uv_files], 'lods': lod_files,
        'parts_meshes': parts, 'skin': skin,
    }
