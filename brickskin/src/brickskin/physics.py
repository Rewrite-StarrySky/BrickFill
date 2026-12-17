"""M3b: everything physical that is derived from the bricks and must stay consistent after an edit.

An `Asset` holds the bricks, the part each brick belongs to (so every part is a union of whole bricks), the smooth skin cut into
closed per-part solids, the sockets, mass and centre of mass per part and in total, box colliders per part, and a stability
verdict. `apply_variant` swaps the bricks of one part (or of an explicit set of bricks) and rebuilds every derived quantity;
the test-suite checks the result against building the edited structure from scratch.

Definitions (stated here so that no number is mistaken for more than it is):
  * mass = occupied voxels x voxel volume x density; the density is a game-style default for a solid body, not a material
    claim (the dataset carries colours only). The centre of mass is the mean of the voxel centres (uniform density).
  * colliders = an exact cover of a part's voxels by disjoint axis-aligned boxes, largest first; they are the blocky volume,
    the smooth skin deviates from them by a small amount that `skin_collider_gap` measures.
  * stability = connection to the ground through stud contacts (upstream's connectivity check) unless a solver-based score
    function is supplied; the report always says which of the two it is. Connectivity is NOT the StableLego force balance.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import manifold3d as m3d
import numpy as np
import trimesh

from .bricks import Brick, DIM, Z_SCALE, canonical_order, grounded_bricks, occupancy  # noqa: F401 (grounded_bricks re-exported)
from .carve import carve_parts
from .coarse import coarsen_parts
from .export_gltf import Socket, top_sockets
from .parts import Box, box_decomposition, largest_box
from .smooth import SkinConfig, from_manifold, smooth_skin

DEFAULT_DENSITY = 1000.0  # kg / m^3
STUD_M = 0.05


@dataclass(frozen=True)
class MassProps:
    mass_kg: float
    com_m: tuple[float, float, float]  # model space, metres, z up (z already scaled by Z_SCALE)
    voxels: int


def mass_props(mask: np.ndarray, stud_m: float = STUD_M, density: float = DEFAULT_DENSITY) -> MassProps:
    idx = np.argwhere(mask)
    if not len(idx):
        return MassProps(0.0, (0.0, 0.0, 0.0), 0)
    centre = (idx + 0.5).mean(axis=0)
    com = (float(centre[0] * stud_m), float(centre[1] * stud_m), float(centre[2] * stud_m * Z_SCALE))
    return MassProps(float(len(idx) * stud_m ** 3 * Z_SCALE * density), com, int(len(idx)))


def merge_colliders(mask: np.ndarray) -> list[Box]:
    """Exact cover of `mask` by disjoint axis-aligned boxes, repeatedly taking the largest box that fits what is left."""
    remaining = mask.copy()
    boxes: list[Box] = []
    while remaining.any():
        box = largest_box(remaining)
        boxes.append(box)
        remaining[box.slices] = False
    return boxes


def stability_report(bricks: list[Brick], brick_part: list[int], scores_fn=None) -> dict:
    """`scores_fn(bricks) -> [x, y, z]` array in the upstream convention (0 empty, < 1 stable, >= 1 unstable) switches the
    verdict to a solver; without it the connectivity check is used and `method` says so."""
    if scores_fn is None:
        method, ok = 'connectivity', grounded_bricks(bricks)
    else:
        scores = scores_fn(bricks)
        method, ok = 'solver', np.array([not (scores[b.slice] >= 1).any() for b in bricks])
    part_ok: dict[int, bool] = {}
    for good, p in zip(ok, brick_part):
        part_ok[p] = part_ok.get(p, True) and bool(good)
    return {'method': method, 'stable': bool(ok.all()), 'unstable_bricks': [b for b, g in zip(bricks, ok) if not g],
            'part_ok': dict(sorted(part_ok.items()))}


def _union_mesh(boxes: list[Box]) -> trimesh.Trimesh:
    cubes = [m3d.Manifold.cube(tuple(float(s) for s in b.shape)).translate(tuple(float(v) for v in b.lo)) for b in boxes]
    return from_manifold(m3d.Manifold.batch_boolean(cubes, m3d.OpType.Add))


def skin_collider_gap(skin: trimesh.Trimesh, boxes: list[Box], n: int = 2000, seed: int = 0) -> dict:
    """How far the visible skin and the box colliders disagree, in voxel units (x stud_m for metres), sampled at `n` points on
    each surface. `skin_outside`: skin points beyond the colliders (the visible mesh pokes out of the physics shape, so
    objects sink into it); `collider_outside`: collider points beyond the skin (invisible ledge: objects hover)."""
    union = _union_mesh(boxes)
    out = {}
    for tag, src, dst in (('skin_outside', skin, union), ('collider_outside', union, skin)):
        points, _ = trimesh.sample.sample_surface(src, n, seed=seed)
        outside = -trimesh.proximity.signed_distance(dst, points)  # trimesh: positive inside
        positive = np.clip(outside, 0.0, None)
        out[tag + '_max'], out[tag + '_p95'], out[tag + '_mean'] = (float(positive.max()), float(np.percentile(positive, 95)),
                                                                     float(positive.mean()))
    out['gap_max'] = max(out['skin_outside_max'], out['collider_outside_max'])
    return out


def labels_from_bricks(bricks: list[Brick], brick_part: list[int]) -> np.ndarray:
    labels = np.zeros((DIM, DIM, DIM), dtype=np.int32)
    for b, p in zip(bricks, brick_part):
        labels[b.slice] = p
    return labels


def initial_brick_parts(bricks: list[Brick], level: str = 'coarse') -> list[int]:
    """Box decomposition of the occupied voxels (`level='fine'`) or its coarsened version (`'coarse'`, `coarse.coarsen_parts`: recognisable
    primitives stay, irregular patches are merged); then every brick joins the part holding most of its voxels, so parts are unions of whole bricks."""
    voxel_labels = box_decomposition(occupancy(bricks))
    if level == 'coarse':
        voxel_labels = coarsen_parts(voxel_labels)
    return [int(np.bincount(voxel_labels[b.slice].ravel()).argmax()) for b in bricks]


@dataclass
class Asset:
    bricks: list[Brick]  # canonical order
    brick_part: list[int]  # part label per brick
    labels: np.ndarray  # [x, y, z] part label, 0 = empty
    cfg: SkinConfig
    stud_m: float
    density: float
    skin: trimesh.Trimesh
    parts: dict[int, trimesh.Trimesh]  # closed solids that tile the skin
    sockets: list[Socket]
    mass: dict[int, MassProps]
    total: MassProps
    colliders: dict[int, list[Box]]
    stability: dict
    timings: dict[str, float] = field(default_factory=dict)

    @property
    def n_colliders(self) -> int:
        return sum(len(v) for v in self.colliders.values())


def _assemble(pairs: list[tuple[Brick, int]], cfg: SkinConfig, stud_m: float, density: float, scores_fn,
              reuse: dict[int, tuple[MassProps, list[Box]]] | None = None) -> Asset:
    """Builds an asset from (brick, part) pairs; parts listed in `reuse` keep their mass and colliders (their voxels are unchanged)."""
    pairs = sorted(pairs, key=lambda bp: bp[0].sort_key)
    bricks, brick_part = [b for b, _ in pairs], [p for _, p in pairs]
    timings: dict[str, float] = {}
    t = time.perf_counter()

    def lap(name: str):
        nonlocal t
        now = time.perf_counter()
        timings[name] = now - t
        t = now

    occ = occupancy(bricks)
    labels = labels_from_bricks(bricks, brick_part)
    skin = smooth_skin(occ, cfg).mesh
    lap('skin')
    parts = carve_parts(skin, labels)
    lap('carve')
    sockets = top_sockets(labels)
    lap('sockets')
    mass: dict[int, MassProps] = {}
    colliders: dict[int, list[Box]] = {}
    for p in sorted(set(brick_part)):
        if reuse and p in reuse:
            mass[p], colliders[p] = reuse[p]
        else:
            mass[p] = mass_props(labels == p, stud_m, density)
    lap('mass')
    for p in sorted(set(brick_part)):
        if p not in colliders:
            colliders[p] = merge_colliders(labels == p)
    lap('colliders')
    stability = stability_report(bricks, brick_part, scores_fn)
    lap('stability')
    return Asset(bricks, brick_part, labels, cfg, stud_m, density, skin, parts, sockets, mass,
                 mass_props(occ, stud_m, density), colliders, stability, timings)


def build_asset(bricks: list[Brick], brick_part: list[int] | None = None, cfg: SkinConfig = SkinConfig(),
                stud_m: float = STUD_M, density: float = DEFAULT_DENSITY, scores_fn=None) -> Asset:
    if brick_part is None:
        brick_part = initial_brick_parts(bricks)
    return _assemble(list(zip(bricks, brick_part)), cfg, stud_m, density, scores_fn)


@dataclass
class EditReport:
    n_removed: int
    n_added: int
    changed_parts: list[int]  # parts whose carved solid differs from before (the swapped part and seam neighbours)
    removed_parts: list[int]
    timings: dict[str, float]


def apply_variant(asset: Asset, part: int, variant: list[Brick], remove: list[Brick] | None = None,
                  scores_fn=None) -> tuple[Asset, EditReport]:
    """Replaces the bricks of `part` (or exactly the bricks in `remove`, which may belong to other parts) by `variant`, labels
    the new bricks `part`, and rebuilds skin, parts, sockets, mass, colliders and stability. Parts whose voxels do not change
    keep their mass and colliders. An empty `variant` deletes the part. Raises if the variant collides with a brick that stays."""
    t0 = time.perf_counter()
    gone = set(remove) if remove is not None else {b for b, p in zip(asset.bricks, asset.brick_part) if p == part}
    kept = [(b, p) for b, p in zip(asset.bricks, asset.brick_part) if b not in gone]
    pairs = kept + [(b, part) for b in variant]
    touched = {p for b, p in zip(asset.bricks, asset.brick_part) if b in gone} | {part}
    reuse = {p: (asset.mass[p], asset.colliders[p]) for p in asset.mass if p not in touched}
    new = _assemble(pairs, asset.cfg, asset.stud_m, asset.density, scores_fn, reuse)
    changed = [p for p in new.parts if p not in asset.parts or not _same_mesh(new.parts[p], asset.parts[p])]
    removed = [p for p in asset.parts if p not in new.parts]
    new.timings['total'] = time.perf_counter() - t0
    return new, EditReport(len(gone), len(variant), changed, removed, new.timings)


def _same_mesh(a: trimesh.Trimesh, b: trimesh.Trimesh) -> bool:
    return a.vertices.shape == b.vertices.shape and np.array_equal(a.vertices, b.vertices) and np.array_equal(a.faces, b.faces)
