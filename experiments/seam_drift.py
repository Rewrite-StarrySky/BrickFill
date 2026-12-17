"""How far does the smooth skin move away from the edit? (skin env, CPU)

For real E4 edits (original structure -> locked + generated region): skin_old and skin_new are built with the default pipeline; points on skin_old that belong to
locked bricks (nearest old voxel unchanged) are binned by their distance to the nearest voxel whose occupancy changed, and the drift of each point
= its distance to skin_new. In an engine, parts
that are not swapped keep their OLD meshes, so the drift near the edit is the size of the step / crack a swapped-in part would meet at its seams.

Usage (skin env): python -I seam_drift.py <dataset_dir> <trials_dir> <out_json> [--max 60] [--methods v0 v0ft v1]
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import trimesh
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e4_fill_eval as e4  # noqa: E402
from brickskin.bricks import canonical_order, occupancy, parse_bricks  # noqa: E402
from brickskin.smooth import SkinConfig, smooth_skin  # noqa: E402

BINS = [(0, 0.5), (0.5, 1), (1, 2), (2, 3), (3, 99)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('data_dir')
    p.add_argument('trials_dir')
    p.add_argument('out_json')
    p.add_argument('--max', type=int, default=60)
    p.add_argument('--methods', nargs='+', default=['v0', 'v0ft', 'v1'])
    p.add_argument('--n_points', type=int, default=3000)
    p.add_argument('--no_volume_match', action='store_true', help='skin without the global volume-matching iso shift')
    a = p.parse_args()
    cases = {(c['structure_id'], c['mode']): c for c in e4.pick_cases(a.data_dir, 40, ['box', 'part', 'suffix'])}
    trials = []
    for path in glob.glob(os.path.join(a.trials_dir, '*', 'trials.jsonl')):
        trials += [json.loads(l) for l in open(path)]
    trials = [t for t in trials if t['method'] in a.methods and t['connected'] and t['seed'] == 0 and t['n_region_bricks'] > 0]
    rng = np.random.default_rng(0)
    rng.shuffle(trials)
    rows, per_bin = [], {b: [] for b in BINS}
    for t in trials[:a.max]:
        case = cases[(t['structure_id'], t['mode'])]
        new_bricks = canonical_order(case['locked'] + parse_bricks(t['new_text']))
        occ_old, occ_new = occupancy(case['bricks']), occupancy(new_bricks)
        changed = occ_old ^ occ_new
        if not changed.any():
            continue
        dist = ndi.distance_transform_edt(~changed)
        cfg = SkinConfig(match_volume=False) if a.no_volume_match else SkinConfig()
        old = smooth_skin(occ_old, cfg).mesh
        new = smooth_skin(occ_new, cfg).mesh
        pts, _ = trimesh.sample.sample_surface(old, a.n_points, seed=0)
        _, drift, _ = trimesh.proximity.closest_point(new, pts)
        cell = tuple(np.clip(np.floor(pts).astype(int), 0, 19).T)
        d = dist[cell]
        nearest = ndi.distance_transform_edt(~occ_old, return_indices=True)[1]  # nearest occupied voxel of the OLD structure for every cell
        belongs_to_edit = changed[tuple(nearest[:, cell[0], cell[1], cell[2]])]
        keep = ~belongs_to_edit  # only points of the skin that belongs to locked (unchanged) bricks: what a neighbouring part would still show
        pts, drift, d = pts[keep], drift[keep], d[keep]
        row = {'method': t['method'], 'mode': t['mode'], 'structure_id': t['structure_id'], 'changed_voxels': int(changed.sum())}
        for lo, hi in BINS:
            m = (d >= lo) & (d < hi)
            if m.sum() >= 20:
                row[f'{lo}-{hi}'] = {'n': int(m.sum()), 'median': float(np.median(drift[m])), 'p95': float(np.percentile(drift[m], 95)), 'max': float(drift[m].max())}
                per_bin[(lo, hi)].append(drift[m])
        rows.append(row)
        print(f'{t["method"]:5s} {t["mode"]:6s} changed {int(changed.sum()):4d} voxels | ' + ' '.join(
            f'{lo}-{hi}: {row[f"{lo}-{hi}"]["max"]:.3f}' for lo, hi in BINS if f'{lo}-{hi}' in row), flush=True)
    summary = {}
    print(f'\n{len(rows)} edits; drift of the OLD skin points (voxel units; 1 voxel = 5 cm) by distance to the nearest changed voxel')
    for (lo, hi), arrs in per_bin.items():
        if arrs:
            all_ = np.concatenate(arrs)
            summary[f'{lo}-{hi}'] = {'points': int(len(all_)), 'median': float(np.median(all_)), 'p95': float(np.percentile(all_, 95)),
                                     'p99': float(np.percentile(all_, 99)), 'max': float(all_.max()), 'frac_over_0.05': float((all_ > 0.05).mean()),
                                     'frac_over_0.1': float((all_ > 0.1).mean())}
            s = summary[f'{lo}-{hi}']
            print(f'  distance {lo}-{hi} voxels: n {s["points"]:6d} median {s["median"]:.3f} p95 {s["p95"]:.3f} p99 {s["p99"]:.3f} max {s["max"]:.3f} | >0.05: {100 * s["frac_over_0.05"]:.1f}%  >0.1: {100 * s["frac_over_0.1"]:.1f}%')
    json.dump({'summary': summary, 'edits': rows}, open(a.out_json, 'w'), indent=1)


if __name__ == '__main__':
    main()
