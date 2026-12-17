"""E1: skin quality of brick -> smooth-mesh converters on StableText2Brick test objects.

Usage: python -I e1_skin_quality.py <dataset_dir> <out_dir> [limit] [workers]

Methods: raw voxel surface, textbook Gaussian+MC (level 0.5), oracle-tuned Gaussian+MC (best sigma per structure chosen
with the ground-truth occupancy, i.e. the strongest version of the baseline), our constrained skin and ablations.
One row per (object, method). Unique objects only: every object has two brick layouts with identical voxels.
"""
import csv
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import trimesh

from brickskin.bricks import occupancy, parse_bricks
from brickskin.data import load_structures
from brickskin.metrics import axis_aligned_area_fraction, mass_metrics, proxy_metrics, solid_at_voxel_centers
from brickskin.smooth import SkinConfig, mesh_report, naive_gaussian_mc, smooth_skin, voxel_surface_mesh

METHODS = ['voxels', 'gauss_mc05', 'gauss_mc_vol07', 'gauss_mc_oracle', 'ours_tube0', 'ours_tube015', 'ours',
           'ours_tube045', 'ours_tube060', 'ours_nopin', 'ours_margin005', 'ours_filled']
# Fidelity is measured with enclosed voids kept (remove_cavities=False); 'ours_filled' is the export default
# (enclosed voids removed), reported separately because filling a void turns its empty voxel centres into "spill".
# 'ours' = default skin (odd x5 upsampling, tube smoothing 0.3); 'ours_tubeXXX' sweep the smoothing strength.
OURS_CFG = {
    'ours_tube0': SkinConfig(tube=0.0, remove_cavities=False),
    'ours_tube015': SkinConfig(tube=0.15, remove_cavities=False),
    'ours': SkinConfig(remove_cavities=False),
    'ours_tube045': SkinConfig(tube=0.45, remove_cavities=False),
    'ours_tube060': SkinConfig(tube=0.60, remove_cavities=False),
    'ours_nopin': SkinConfig(pin_planes=False, remove_cavities=False),
    'ours_margin005': SkinConfig(margin=0.05, remove_cavities=False),
    'ours_filled': SkinConfig(remove_cavities=True),
}


def build(method: str, occ: np.ndarray):
    if method == 'voxels':
        return voxel_surface_mesh(occ)
    if method == 'gauss_mc05':
        return naive_gaussian_mc(occ, sigma=1.0, level=0.5)
    if method == 'gauss_mc_vol07':  # what a practitioner would do without ground truth: fixed sigma, volume-matched level
        return naive_gaussian_mc(occ, sigma=0.7, level=None)
    if method == 'gauss_mc_oracle':  # sigma chosen per structure with the ground-truth occupancy (strongest baseline)
        best, best_iou = None, -1.0
        for sigma in (0.5, 0.7, 1.0):
            mesh = naive_gaussian_mc(occ, sigma=sigma, level=None)
            if not len(mesh.faces):
                continue
            inside = solid_at_voxel_centers(mesh, occ.shape)
            iou = (inside & occ).sum() / max((inside | occ).sum(), 1)
            if iou > best_iou:
                best, best_iou = mesh, iou
        return best if best is not None else trimesh.Trimesh()  # empty mesh = the baseline lost the object
    return smooth_skin(occ, OURS_CFG[method]).mesh


def process(job):
    structure_id, object_id, category_id, bricks_txt = job
    occ = occupancy(parse_bricks(bricks_txt))
    rows = []
    for method in METHODS:
        row = {'structure_id': structure_id, 'object_id': object_id, 'category_id': category_id, 'method': method,
               'n_voxels': int(occ.sum()), 'failed': False}
        t0 = time.perf_counter()
        try:
            mesh = build(method, occ)
            row['seconds'] = time.perf_counter() - t0
            if len(mesh.faces):
                row.update({k: v for k, v in mesh_report(mesh, int(occ.sum())).items() if k != 'volume_ratio'})
            row.update(proxy_metrics(mesh, occ))
            row.update(mass_metrics(mesh, occ))
            row['axis_aligned_area'] = axis_aligned_area_fraction(mesh)
            row.setdefault('n_faces', 0)
        except Exception as exc:  # a converter crashing on a structure is itself a result
            row.update({'failed': True, 'error': f'{type(exc).__name__}: {exc}'[:120], 'seconds': time.perf_counter() - t0})
        rows.append(row)
    return rows


def main(data_dir: str, out_dir: str, limit: int | None, workers: int):
    os.makedirs(out_dir, exist_ok=True)
    seen, jobs = set(), []
    for s in load_structures(data_dir, 'test'):
        if s.object_id in seen:
            continue
        seen.add(s.object_id)
        jobs.append((s.structure_id, s.object_id, s.category_id, ''.join(b.to_txt() for b in s.bricks)))
    if limit:
        rng = np.random.default_rng(0)
        jobs = [jobs[i] for i in sorted(rng.choice(len(jobs), size=min(limit, len(jobs)), replace=False))]
    print(f'{len(jobs)} unique test objects, {len(METHODS)} methods, {workers} workers')
    t0, rows = time.perf_counter(), []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, r in enumerate(pool.map(process, jobs, chunksize=2), start=1):
            rows.extend(r)
            if i % 100 == 0:
                print(f'  {i}/{len(jobs)} objects ({time.perf_counter() - t0:.0f}s)', flush=True)
    fields = sorted({k for r in rows for k in r}, key=lambda k: (k not in ('structure_id', 'object_id', 'category_id', 'method'), k))
    path = os.path.join(out_dir, 'e1_metrics.csv')
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f'saved {len(rows)} rows to {path} in {time.perf_counter() - t0:.0f}s')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 and int(sys.argv[3]) > 0 else None,
         int(sys.argv[4]) if len(sys.argv) > 4 else min(16, os.cpu_count() or 4))
