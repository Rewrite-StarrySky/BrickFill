"""Generates part variants with BrickFill for held-out structures (GPU). The result feeds E3b (physics after a swap) and the
engine demo; the quality of the variants themselves is E4.

Usage (gen env): python -I make_variants.py <dataset_dir> <out_dir> [--mode v0|v1] [--adapter <dir>] [--n 30] [--k 4]
                 [--max_parts 3] [--min_bricks 6]
Writes <out_dir>/variants.jsonl (one accepted variant per line, resumable) and <out_dir>/structures.jsonl (what was skipped and why).
"""
import argparse
import json
import os
import time

import numpy as np

from brickskin.bricks import bricks_to_txt, canonical_order
from brickskin.data import load_structures
from brickskin.physics import build_asset
from brickskin.variants import bricks_in_box, generate_variants, is_pure, part_box


def pick_structures(data_dir: str, n: int, min_bricks: int = 60, seed: int = 0):
    seen, structures = set(), []
    for s in load_structures(data_dir, 'test'):
        if s.object_id not in seen and len(s.bricks) >= min_bricks:
            seen.add(s.object_id)
            structures.append(s)
    return [structures[int(i)] for i in np.random.default_rng(seed).permutation(len(structures))[:n]]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('data_dir')
    p.add_argument('out_dir')
    p.add_argument('--mode', choices=['v0', 'v1'], default='v0')
    p.add_argument('--adapter', default=None)
    p.add_argument('--n', type=int, default=30)
    p.add_argument('--k', type=int, default=4)
    p.add_argument('--max_parts', type=int, default=3)
    p.add_argument('--min_bricks', type=int, default=6)
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    from brickskin.fill.editor import BrickFillGPT
    editor = (BrickFillGPT(use_gurobi=False, mode='v0') if a.mode == 'v0'
              else BrickFillGPT(model_name=a.adapter, use_gurobi=False, mode='v1'))
    done = set()
    path_s = os.path.join(a.out_dir, 'structures.jsonl')
    if os.path.exists(path_s):
        done = {json.loads(line)['structure_id'] for line in open(path_s)}
    with open(os.path.join(a.out_dir, 'variants.jsonl'), 'a') as fv, open(path_s, 'a') as fs:
        for si, s in enumerate(pick_structures(a.data_dir, a.n)):
            if s.structure_id in done:
                continue
            t0 = time.perf_counter()
            bricks = canonical_order(s.bricks)
            asset = build_asset(bricks)
            candidates = []
            for part in sorted(asset.mass):
                box, _ = part_box(asset, part)
                inside = bricks_in_box(asset, box)
                candidates.append((part, is_pure(asset, part, box), len(inside), asset.mass[part].voxels))
            usable = sorted([c for c in candidates if c[1] and c[2] >= a.min_bricks], key=lambda c: -c[3])[:a.max_parts]
            record = {'structure_id': s.structure_id, 'object_id': s.object_id, 'caption': s.captions[0], 'n_bricks': len(bricks),
                      'n_parts': len(candidates), 'n_pure_parts': sum(c[1] for c in candidates),
                      'parts_used': [c[0] for c in usable], 'mode': a.mode, 'stats': {}}
            for part, _, _, _ in usable:
                variants, stats = generate_variants(editor, asset, part, s.captions[0], k=a.k)
                record['stats'][str(part)] = {**stats, 'accepted': len(variants)}
                for v in variants:
                    fv.write(json.dumps({'structure_id': s.structure_id, 'part': part, 'seed': v.seed, 'new': bricks_to_txt(v.new),
                                         'remove': bricks_to_txt(v.remove), 'stable': v.stable, 'n_regenerations': v.n_regenerations,
                                         'seconds': v.seconds, 'iou_to_original': v.iou_to_original}) + '\n')
                fv.flush()
            record['seconds'] = time.perf_counter() - t0
            fs.write(json.dumps(record) + '\n')
            fs.flush()
            print(f'[{si + 1}/{a.n}] {s.structure_id[:8]} parts {record["n_parts"]} (pure {record["n_pure_parts"]}) used {record["parts_used"]} '
                  f'accepted {[r["accepted"] for r in record["stats"].values()]} in {record["seconds"]:.0f}s', flush=True)


if __name__ == '__main__':
    main()
