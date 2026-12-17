"""M2: decomposition of a voxel structure into parts (axis-aligned boxes, largest first, then merged).

Furniture and vehicles are mostly made of slabs, columns and blocks, so repeatedly peeling off the largest axis-aligned
box that fits inside the remaining voxels tends to recover seat / back / arms / legs without any learning.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi

FACE_NEIGHBOURS = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))


@dataclass(frozen=True)
class Box:
    lo: tuple[int, int, int]  # inclusive
    hi: tuple[int, int, int]  # exclusive

    @property
    def shape(self) -> tuple[int, int, int]:
        return tuple(h - l for l, h in zip(self.lo, self.hi))

    @property
    def volume(self) -> int:
        return int(np.prod(self.shape))

    @property
    def slices(self) -> tuple[slice, slice, slice]:
        return tuple(slice(l, h) for l, h in zip(self.lo, self.hi))


def largest_box(remaining: np.ndarray) -> Box | None:
    """Axis-aligned box lying entirely inside `remaining` with maximum volume (ties: the blockier one)."""
    idx = np.argwhere(remaining)
    if not len(idx):
        return None
    lo, hi = idx.min(axis=0), idx.max(axis=0) + 1
    sub = remaining[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    nx, ny, nz = sub.shape
    integral = np.zeros((nx + 1, ny + 1, nz + 1), dtype=np.int32)  # 3D summed-volume table
    integral[1:, 1:, 1:] = sub.cumsum(0).cumsum(1).cumsum(2)

    ya, yb = np.triu_indices(ny + 1, k=1)
    za, zb = np.triu_indices(nz + 1, k=1)
    Ya, Yb, Za, Zb = ya[:, None], yb[:, None], za[None, :], zb[None, :]
    area = (Yb - Ya) * (Zb - Za)
    min_yz = np.minimum(Yb - Ya, Zb - Za)
    best_score, best = -1, None
    for xa in range(nx):
        for xb in range(xa + 1, nx + 1):
            count = (integral[xb, Yb, Zb] - integral[xa, Yb, Zb] - integral[xb, Ya, Zb] + integral[xa, Ya, Zb]
                     - integral[xb, Yb, Za] + integral[xa, Yb, Za] + integral[xb, Ya, Za] - integral[xa, Ya, Za])
            volume = (xb - xa) * area
            full = count == volume
            if not full.any():
                continue
            score = np.where(full, volume * 1000 + np.minimum(min_yz, xb - xa), -1)  # volume first, then blockiness
            k = np.unravel_index(score.argmax(), score.shape)
            if score[k] > best_score:
                best_score = score[k]
                best = Box((int(lo[0] + xa), int(lo[1] + ya[k[0]]), int(lo[2] + za[k[1]])),
                           (int(lo[0] + xb), int(lo[1] + yb[k[0]]), int(lo[2] + zb[k[1]])))
    return best


def _interface_areas(labels: np.ndarray) -> dict[tuple[int, int], int]:
    """Number of shared voxel faces between every pair of touching labels."""
    areas: dict[tuple[int, int], int] = {}
    for axis in range(3):
        a = np.moveaxis(labels, axis, 0)
        lo, hi = a[:-1], a[1:]
        mask = (lo > 0) & (hi > 0) & (lo != hi)
        for p, q in zip(lo[mask], hi[mask]):
            key = (int(min(p, q)), int(max(p, q)))
            areas[key] = areas.get(key, 0) + 1
    return areas


def _assign_leftovers(labels: np.ndarray, rem: np.ndarray) -> None:
    """Gives every unassigned voxel the most frequent label among its already-labelled face neighbours."""
    rem = rem.copy()
    while rem.any():
        progressed = False
        for x, y, z in np.argwhere(rem):
            votes: dict[int, int] = {}
            for dx, dy, dz in FACE_NEIGHBOURS:
                nx, ny, nz = x + dx, y + dy, z + dz
                if 0 <= nx < labels.shape[0] and 0 <= ny < labels.shape[1] and 0 <= nz < labels.shape[2] and labels[nx, ny, nz] > 0:
                    votes[int(labels[nx, ny, nz])] = votes.get(int(labels[nx, ny, nz]), 0) + 1
            if votes:
                labels[x, y, z] = max(votes, key=votes.get)
                rem[x, y, z] = False
                progressed = True
        if not progressed:  # voxels not connected to any part (cannot happen for connected structures)
            labels[rem] = labels.max() + 1
            break


def _merge_small(labels: np.ndarray, min_volume: int) -> np.ndarray:
    """Merges parts smaller than `min_volume` voxels into the neighbour they share the largest interface with."""
    while True:
        volumes = np.bincount(labels.ravel(), minlength=labels.max() + 1)
        small = [l for l in range(1, len(volumes)) if 0 < volumes[l] < min_volume]
        if not small:
            break
        areas = _interface_areas(labels)
        small.sort(key=lambda l: volumes[l])
        merged = False
        for l in small:
            partners = {(q if p == l else p): a for (p, q), a in areas.items() if l in (p, q)}
            if partners:
                target = max(partners, key=partners.get)
                labels[labels == l] = target
                merged = True
                break
        if not merged:
            break
    _, inverse = np.unique(labels, return_inverse=True)  # relabel 1..N (0 stays background)
    return inverse.reshape(labels.shape).astype(np.int32)


def _merge_by_fill(labels: np.ndarray, fill_threshold: float, max_ratio: float) -> np.ndarray:
    """Merges a part into a larger neighbour when their union still fills its bounding box (>= fill_threshold) and the
    smaller one is at most `max_ratio` of the larger one. Slab edge fragments rejoin their slab; a leg never merges
    into the table top because their union leaves most of the bounding box empty."""
    while True:
        infos = {p.label: p for p in part_infos(labels)}
        best, best_key = None, None
        for (p, q), area in _interface_areas(labels).items():
            small, big = (p, q) if infos[p].volume <= infos[q].volume else (q, p)
            if infos[small].volume > max_ratio * infos[big].volume:
                continue
            lo = np.minimum(infos[small].lo, infos[big].lo)
            hi = np.maximum(infos[small].hi, infos[big].hi)
            fill = (infos[small].volume + infos[big].volume) / float(np.prod(hi - lo))
            if fill >= fill_threshold and (best_key is None or (fill, area) > best_key):
                best, best_key = (small, big), (fill, area)
        if best is None:
            break
        labels[labels == best[0]] = best[1]
    _, inverse = np.unique(labels, return_inverse=True)
    return inverse.reshape(labels.shape).astype(np.int32)


def _merge_slabs(labels: np.ndarray, max_ratio: float, max_height: int = 3) -> np.ndarray:
    """Merges a flat part into an adjacent flat part when it lies within the same height range: rim fragments of a round
    table top or the edge pieces of a seat rejoin their slab even though the union is not box-shaped."""
    while True:
        infos = {p.label: p for p in part_infos(labels)}

        def flat(p):
            return p.shape[2] <= max_height and p.shape[2] <= min(p.shape[0], p.shape[1])

        best, best_area = None, 0
        for (p, q), area in _interface_areas(labels).items():
            small, big = (p, q) if infos[p].volume <= infos[q].volume else (q, p)
            a, b = infos[big], infos[small]
            if (flat(a) and flat(b) and b.volume <= max_ratio * a.volume
                    and b.lo[2] >= a.lo[2] and b.hi[2] <= a.hi[2] and area > best_area):
                best, best_area = (small, big), area
        if best is None:
            break
        labels[labels == best[0]] = best[1]
    _, inverse = np.unique(labels, return_inverse=True)
    return inverse.reshape(labels.shape).astype(np.int32)


def box_decomposition(occ: np.ndarray, min_box_volume: int = 4, min_part_volume: int | None = None,
                      min_part_fraction: float = 0.03, fill_threshold: float = 0.85, max_ratio: float = 0.5,
                      slab_ratio: float = 0.6) -> np.ndarray:
    """Part label grid (0 = empty, 1..N = parts).

    Greedy largest boxes -> leftover voxels attached to a neighbour -> parts smaller than
    max(10, min_part_fraction * total voxels) merged into their best-connected neighbour -> fill-based merging."""
    rem = occ.copy()
    labels = np.zeros(occ.shape, dtype=np.int32)
    n = 0
    while rem.any():
        box = largest_box(rem)
        if box is None or box.volume < min_box_volume:
            break
        n += 1
        labels[box.slices] = n
        rem[box.slices] = False
    if rem.any():
        _assign_leftovers(labels, rem)
    if min_part_volume is None:
        min_part_volume = max(10, int(round(min_part_fraction * occ.sum())))
    labels = _merge_small(labels, min_part_volume)
    labels = _merge_by_fill(labels, fill_threshold, max_ratio)
    labels = _merge_slabs(labels, slab_ratio)
    return _merge_small(labels, min_part_volume)


@dataclass(frozen=True)
class PartInfo:
    label: int
    volume: int
    lo: tuple[int, int, int]
    hi: tuple[int, int, int]
    on_ground: bool

    @property
    def shape(self) -> tuple[int, int, int]:
        return tuple(h - l for l, h in zip(self.lo, self.hi))


def part_infos(labels: np.ndarray) -> list[PartInfo]:
    infos = []
    for l in range(1, int(labels.max()) + 1):
        idx = np.argwhere(labels == l)
        if not len(idx):
            continue
        infos.append(PartInfo(l, len(idx), tuple(int(v) for v in idx.min(0)), tuple(int(v) + 1 for v in idx.max(0)),
                              bool(idx[:, 2].min() == 0)))
    return infos


def connected_parts(labels: np.ndarray) -> bool:
    """True if every part is a single face-connected piece (sanity check used by the tests)."""
    for l in range(1, int(labels.max()) + 1):
        if ndi.label(labels == l)[1] != 1:
            return False
    return True
