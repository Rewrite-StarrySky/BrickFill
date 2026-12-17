"""E3b: physical consistency after a part swap (CPU). For every variant in <variants_dir>/variants.jsonl: `apply_variant` on the
asset built from the original structure, against building the edited structure from scratch.

Usage (skin env): python -I e3b_physics.py <dataset_dir> <variants_dir> <out_dir> [--workers 16] [--gap_samples 2000]
Per variant: mass / centre-of-mass difference to the scratch build, collider counts (merged vs one per brick), exact equality of
colliders, sockets, stability flags and meshes, tiling error and closedness of the parts, skin-to-collider gap (voxel units),
stability verdict (connectivity, no solver), timings of the swap and of the scratch build. Writes <out_dir>/e3b.jsonl + summary.json.
"""
import argparse
import json
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from brickskin.bricks import canonical_order, parse_bricks
from brickskin.data import load_structures
from brickskin.physics import apply_variant, build_asset, skin_collider_gap

_STRUCTURES = None


def _init(data_dir):
    global _STRUCTURES
    _STRUCTURES = {s.structure_id: s for s in load_structures(data_dir, 'test')}


def _meshes_equal(a, b):
    return a.keys() == b.keys() and all(np.array_equal(a[k].vertices, b[k].vertices) and np.array_equal(a[k].faces, b[k].faces) for k in a)


def run_structure(args):
    structure_id, variants, gap_samples = args
    s = _STRUCTURES[structure_id]
    bricks = canonical_order(s.bricks)
    asset = build_asset(bricks)
    rows = []
    for v in variants:
        new, remove = parse_bricks(v['new']), parse_bricks(v['remove'])
        edited, report = apply_variant(asset, v['part'], new, remove=remove)
        scratch = build_asset(edited.bricks, edited.brick_part)
        gap = skin_collider_gap(edited.skin, [b for boxes in edited.colliders.values() for b in boxes], n=gap_samples)
        part_volume = sum(m.volume for m in edited.parts.values())
        rows.append({
            'structure_id': structure_id, 'part': v['part'], 'seed': v['seed'], 'n_bricks_before': len(asset.bricks),
            'n_bricks_after': len(edited.bricks), 'n_removed': report.n_removed, 'n_added': report.n_added,
            'mass_before': asset.total.mass_kg, 'mass_after': edited.total.mass_kg,
            'mass_diff_vs_scratch': abs(edited.total.mass_kg - scratch.total.mass_kg),
            'com_diff_vs_scratch_m': float(np.linalg.norm(np.array(edited.total.com_m) - np.array(scratch.total.com_m))),
            'com_shift_m': float(np.linalg.norm(np.array(edited.total.com_m) - np.array(asset.total.com_m))),
            'colliders_after': edited.n_colliders, 'colliders_per_brick': edited.n_colliders / len(edited.bricks),
            'colliders_equal': edited.colliders == scratch.colliders, 'sockets_equal': edited.sockets == scratch.sockets,
            'stability_equal': edited.stability['stable'] == scratch.stability['stable'] and edited.stability['part_ok'] == scratch.stability['part_ok'],
            'meshes_equal': _meshes_equal(edited.parts, scratch.parts) and np.array_equal(edited.skin.vertices, scratch.skin.vertices),
            'parts_closed': all(m.is_watertight for m in edited.parts.values()),
            'tiling_error': abs(part_volume - edited.skin.volume) / edited.skin.volume,
            'stable_after': bool(edited.stability['stable']), 'stable_before': bool(asset.stability['stable']),
            'gap': gap, 'swap_seconds': report.timings['total'], 'scratch_seconds': sum(scratch.timings.values()),
            'swap_breakdown': {k: v_ for k, v_ in report.timings.items() if k != 'total'},
        })
    return rows


def summarize(rows):
    def q(key, fn):
        return float(fn([r[key] for r in rows]))
    gap_max = [r['gap']['gap_max'] for r in rows]
    summary = {
        'n_variants': len(rows), 'n_structures': len({r['structure_id'] for r in rows}),
        'max_mass_diff_kg': q('mass_diff_vs_scratch', np.max), 'max_com_diff_m': q('com_diff_vs_scratch_m', np.max),
        'colliders_equal': float(np.mean([r['colliders_equal'] for r in rows])), 'sockets_equal': float(np.mean([r['sockets_equal'] for r in rows])),
        'stability_equal': float(np.mean([r['stability_equal'] for r in rows])), 'meshes_equal': float(np.mean([r['meshes_equal'] for r in rows])),
        'parts_closed': float(np.mean([r['parts_closed'] for r in rows])), 'max_tiling_error': q('tiling_error', np.max),
        'colliders_per_brick_median': q('colliders_per_brick', np.median), 'stable_after': float(np.mean([r['stable_after'] for r in rows])),
        'stable_before': float(np.mean([r['stable_before'] for r in rows])),
        'gap_max_median': float(np.median(gap_max)), 'gap_max_p95': float(np.percentile(gap_max, 95)),
        'skin_outside_max_median': float(np.median([r['gap']['skin_outside_max'] for r in rows])),
        'collider_outside_max_median': float(np.median([r['gap']['collider_outside_max'] for r in rows])),
        'swap_seconds_median': q('swap_seconds', np.median), 'scratch_seconds_median': q('scratch_seconds', np.median),
    }
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument('data_dir')
    p.add_argument('variants_dir')
    p.add_argument('out_dir')
    p.add_argument('--workers', type=int, default=16)
    p.add_argument('--gap_samples', type=int, default=2000)
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    by_structure = defaultdict(list)
    for line in open(os.path.join(a.variants_dir, 'variants.jsonl')):
        v = json.loads(line)
        by_structure[v['structure_id']].append(v)
    jobs = [(sid, vs, a.gap_samples) for sid, vs in by_structure.items()]
    rows = []
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_init, initargs=(a.data_dir,)) as pool, \
            open(os.path.join(a.out_dir, 'e3b.jsonl'), 'w') as f:
        for k, out in enumerate(pool.map(run_structure, jobs), start=1):
            for r in out:
                f.write(json.dumps(r) + '\n')
            rows.extend(out)
            print(f'  structures {k}/{len(jobs)}, variants {len(rows)}', flush=True)
    summary = summarize(rows)
    with open(os.path.join(a.out_dir, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
