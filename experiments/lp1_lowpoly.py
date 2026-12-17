"""LP1: does the budgeted low-poly output meet its triangle budget, and what does it cost in fidelity? (skin env, CPU, parallel)

Usage (skin env): python -I lp1_lowpoly.py <dataset_dir> <out_json> [--n 40] [--workers 8]
For N held-out assets (coarse parts) and budgets 500 / 1000 / 2000 / 4000 triangles in total over all parts:
  calibrated : `lowpoly_parts` (decimation target chosen so that the PARTS total lands on the budget)
  naive      : decimate the whole skin to the budget, then carve (the parts then hold more triangles than the budget)
  segmented  : decimate the whole skin to the budget and split its triangles among the parts (open parts, total = budget, assembled they are exactly the skin)
Reported per run: parts triangle total, ratio to the budget, parts closed and manifold, tiling error, Hausdorff deviation of the decimated skin from the
full skin (voxel units, 1 voxel = 5 cm), share of voxel centres lost, seconds."""
import argparse
import json
import statistics as st
import sys
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from brickskin.bricks import canonical_order, occupancy  # noqa: E402
from brickskin.carve import carve_parts  # noqa: E402
from brickskin.lod import decimate, deviation  # noqa: E402
from brickskin.lowpoly import assembled_is_closed, lowpoly_parts, segment_skin  # noqa: E402
from brickskin.metrics import proxy_metrics  # noqa: E402
from brickskin.physics import initial_brick_parts, labels_from_bricks  # noqa: E402
from brickskin.smooth import SkinConfig, smooth_skin  # noqa: E402
from e3_export_many import pick  # noqa: E402

BUDGETS = (500, 1000, 2000, 4000)


def run(args):
    sid, bricks = args
    bricks = canonical_order(bricks)
    occ = occupancy(bricks)
    labels = labels_from_bricks(bricks, initial_brick_parts(bricks))
    skin = smooth_skin(occ, SkinConfig()).mesh
    rows = []
    for budget in BUDGETS:
        t0 = time.perf_counter()
        cal = lowpoly_parts(skin, labels, budget)
        t_cal = time.perf_counter() - t0
        naive_low = decimate(skin, budget)
        naive_parts = carve_parts(naive_low, labels)
        t0 = time.perf_counter()
        seg_parts = segment_skin(naive_low, naive_parts)
        t_seg = time.perf_counter() - t0
        for tag, low, parts, seconds in (('calibrated', cal.skin, cal.parts, t_cal), ('naive', naive_low, naive_parts, None), ('segmented', naive_low, seg_parts, t_seg)):
            total = int(sum(len(m.faces) for m in parts.values()))
            dev = deviation(low, skin, n=1200)
            seg = tag == 'segmented'
            rows.append({'structure_id': sid, 'budget': budget, 'method': tag, 'triangles': total, 'ratio': total / budget,
                         'closed': assembled_is_closed(parts) if seg else all(m.is_watertight for m in parts.values()),
                         'parts_kept': len(parts) / max(len(naive_parts), 1), 'min_part_triangles': int(min(len(m.faces) for m in parts.values())),
                         'tiling_error': (abs(sum(m.area for m in parts.values()) - low.area) / low.area) if seg else abs(sum(m.volume for m in parts.values()) - low.volume) / low.volume,
                         'hausdorff': dev['hausdorff'], 'mean_dev': (dev['coarse_to_fine_mean'] + dev['fine_to_coarse_mean']) / 2,
                         'centres_lost': proxy_metrics(low, occ)['miss_rate'], 'seconds': seconds, 'iterations': cal.iterations if tag == 'calibrated' else None})
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument('data_dir')
    p.add_argument('out_json')
    p.add_argument('--n', type=int, default=40)
    p.add_argument('--workers', type=int, default=8)
    a = p.parse_args()
    jobs = [(s.structure_id, s.bricks) for s in pick(a.data_dir, a.n)]
    rows = []
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for out in pool.map(run, jobs):
            rows.extend(out)
    json.dump(rows, open(a.out_json, 'w'))
    print(f'{len(jobs)} assets')
    print(f'{"budget":>6s} {"method":10s} {"triangles (median)":>19s} {"ratio median [p5, p95]":>24s} {"within 15%":>10s} {"closed":>7s} {"Hausdorff median / p95":>24s} {"centres lost":>12s} {"sec":>6s}')
    for budget in BUDGETS:
        for tag in ('calibrated', 'naive', 'segmented'):
            r = [x for x in rows if x['budget'] == budget and x['method'] == tag]
            ratio = sorted(x['ratio'] for x in r)
            hd = sorted(x['hausdorff'] for x in r)
            sec = [x['seconds'] for x in r if x['seconds'] is not None]
            print(f'{budget:6d} {tag:10s} {int(st.median(x["triangles"] for x in r)):19d} {st.median(ratio):8.2f} [{ratio[int(0.05 * len(r))]:.2f}, {ratio[int(0.95 * len(r))]:.2f}] '
                  f'{100 * np.mean([abs(x["ratio"] - 1) <= 0.15 for x in r]):9.0f}% {100 * np.mean([x["closed"] for x in r]):6.0f}% {st.median(hd):10.3f} / {hd[int(0.95 * len(r))]:<9.3f}'
                  f'{100 * np.mean([x["centres_lost"] for x in r]):11.2f}% {st.median(sec) if sec else float("nan"):6.2f}'
                  + (f' | parts kept {100 * np.mean([x["parts_kept"] for x in r]):.0f}%, smallest part {int(st.median(x["min_part_triangles"] for x in r))} triangles (median)' if tag == 'segmented' else ''))


if __name__ == '__main__':
    main()
