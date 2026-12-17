"""Exports `*.parts.glb` + `*.meta.json` for N held-out structures (CPU, parallel) so that `e3_blender_import.py` can test them at scale.

Usage (skin env): python -I e3_export_many.py <dataset_dir> <out_dir> [--n 40] [--workers 12] [--uv] [--lods]
Parts are unions of whole bricks (`initial_brick_parts`); the same structures as `make_variants.py` / E4 (seeded permutation of unique test objects)."""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from brickskin.bricks import canonical_order, occupancy
from brickskin.data import load_structures
from brickskin.export_gltf import export_asset
from brickskin.physics import initial_brick_parts, labels_from_bricks
from brickskin.smooth import SkinConfig


def pick(data_dir, n, min_bricks=60, seed=0):
    seen, structures = set(), []
    for s in load_structures(data_dir, 'test'):
        if s.object_id not in seen and len(s.bricks) >= min_bricks:
            seen.add(s.object_id)
            structures.append(s)
    return [structures[int(i)] for i in np.random.default_rng(seed).permutation(len(structures))[:n]]


def export_one(args):
    out_dir, sid, category, bricks, uv, lods = args
    bricks = canonical_order(bricks)
    parts = initial_brick_parts(bricks)
    labels = labels_from_bricks(bricks, parts)
    name = f'{category}_{sid[:8]}'
    rep = export_asset(os.path.join(out_dir, name), name, occupancy(bricks), labels, bricks, SkinConfig(tube=0.3), lods=(8000, 3000, 1000) if lods else (), uv=uv)
    return {'name': name, 'structure_id': sid, 'category': category, 'bricks': len(bricks), 'parts': rep['parts'], 'sockets': rep['sockets'],
            'all_parts_closed': bool(rep['all_parts_closed']), 'tiling_error': float(rep['tiling_error']),
            'triangles_parts': rep['triangles_parts'], 'triangles_baked': rep['triangles_baked'],
            'lods': [(l['target'], l['triangles'], l['all_parts_closed']) for l in rep['lods']]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('data_dir')
    p.add_argument('out_dir')
    p.add_argument('--n', type=int, default=40)
    p.add_argument('--workers', type=int, default=12)
    p.add_argument('--uv', action='store_true', help='also write <name>.parts.uv.glb with xatlas UV0')
    p.add_argument('--lods', action='store_true', help='also write parts LODs (whole skin decimated to 8000 / 3000 / 1000 triangles, then carved)')
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    jobs = [(a.out_dir, s.structure_id, s.category_id, s.bricks, a.uv, a.lods) for s in pick(a.data_dir, a.n)]
    rows = []
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for k, r in enumerate(pool.map(export_one, jobs), start=1):
            rows.append(r)
            print(f'[{k}/{len(jobs)}] {r["name"]}: {r["parts"]} parts, {r["sockets"]} sockets, closed={r["all_parts_closed"]}', flush=True)
    with open(os.path.join(a.out_dir, 'export_report.json'), 'w') as f:
        json.dump(rows, f, indent=1)


if __name__ == '__main__':
    main()
