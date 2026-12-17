"""E4: region editing on held-out structures (test split): BrickFill V0 / V1 against two baselines that do not lock the rest.

Usage (gen env): python -I e4_fill_eval.py <dataset_dir> <out_dir> [--v1 <adapter_dir>] [--n 40] [--seeds 2]
                 [--modes box part suffix] [--methods v0 v1 full prefix] [--summary-only]
Every (structure, region, seed) is a trial. The original bricks of the region are the ground truth for the original caption.
  v0      released BrickGPT, locked bricks written into the context (training-free)
  v1      fill-in-the-middle LoRA (`--v1`), locked bricks in the prompt
  v0ft    V0 decoding (locked bricks written into the context) with the fine-tuned weights of `--v1`: separates the effect of the
          fine-tuning from the effect of the FIM prompt format
  full    regenerate the whole structure from the caption (nothing locked)
  prefix  lock the bricks before the first region brick in canonical order, regenerate everything after it
  retrieve  kit-bash baseline (CPU, no model): paste the region of the best context-matched, compatible same-category training structure
All four use the same constrained decoding (valid, supported bricks only) and the same rollback repair, so they differ only in
what is locked and what the model sees. Stability is the connectivity check (no Gurobi licence yet): `connected`, not `stable`.
Writes <out_dir>/trials.jsonl (resumable, one line per trial) and <out_dir>/summary.json.
"""
import argparse
import json
import math
import os
import time
from collections import defaultdict

import numpy as np

from brickskin.bricks import DIM, bricks_to_txt, canonical_order, grounded_bricks, occupancy, parse_bricks
from brickskin.data import load_structures
from brickskin.fill.data import random_box
from brickskin.fill.region import split_bricks
from brickskin.fill.retrieval import RetrievalIndex


def pick_cases(data_dir: str, n: int, modes: list[str], seed0: int = 0, min_bricks: int = 60):
    seen, structures = set(), []
    for s in load_structures(data_dir, 'test'):
        if s.object_id not in seen and len(s.bricks) >= min_bricks:
            seen.add(s.object_id)
            structures.append(s)
    order = np.random.default_rng(seed0).permutation(len(structures))[:n]
    cases = []
    for rank, i in enumerate(order):
        s = structures[int(i)]
        bricks = canonical_order(s.bricks)
        for m, mode in enumerate(modes):
            rng = np.random.default_rng([seed0, rank, m])
            for _ in range(20):
                lo, hi = random_box(bricks, rng, mode)
                box = np.zeros((DIM, DIM, DIM), dtype=bool)
                box[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = True
                locked, inside, region = split_bricks(bricks, box)
                if locked and 0.05 <= len(inside) / len(bricks) <= 0.7:
                    cases.append({'object_id': s.object_id, 'structure_id': s.structure_id, 'category_id': s.category_id,
                                  'caption': s.captions[0], 'mode': mode,
                                  'bricks': bricks, 'box': box, 'corners': (lo, hi), 'locked': locked, 'inside': inside,
                                  'region': region})
                    break
    return cases


RETRIEVAL: dict[str, RetrievalIndex] = {}


def build_retrieval(data_dir: str, categories: set[str]) -> None:
    donors: dict[str, list] = {c: [] for c in categories}
    for s in load_structures(data_dir, 'train'):
        if s.category_id in donors:
            donors[s.category_id].append((s.structure_id, s.bricks))
    for c, d in donors.items():
        RETRIEVAL[c] = RetrievalIndex(d)
        print(f'  retrieval index {c}: {len(d)} donors', flush=True)


def run_method(method: str, editors: dict, case: dict, seed: int) -> dict:
    bricks, caption = case['bricks'], case['caption']
    if method == 'retrieve':
        t0 = time.perf_counter()
        res = RETRIEVAL[case['category_id']].fill(case['locked'], case['region'], case['box'])
        out = canonical_order(case['locked'] + res['new'])
        return {'bricks': out, 'new': res['new'], 'stable': bool(grounded_bricks(out).all()), 'n_regenerations': 0,
                'seconds': time.perf_counter() - t0}
    if method in ('v0', 'v1', 'v0ft'):
        return editors[method].fill(caption, case['locked'], case['region'], seed, case['corners'])
    if method == 'full':
        return editors['v0'].fill(caption, [], np.ones((DIM, DIM, DIM), dtype=bool), seed)
    if method == 'prefix':
        k0 = min(b.sort_key for b in case['inside'])
        prefix = [b for b in bricks if b.sort_key < k0]
        occupied = occupancy(prefix) if prefix else np.zeros((DIM, DIM, DIM), dtype=bool)
        return editors['v0'].fill(caption, prefix, ~occupied, seed)
    raise ValueError(method)


def score(result: dict, case: dict) -> dict:
    out = result['bricks']
    occupancy(out)  # raises on overlap / out of bounds
    locked, inside, region = case['locked'], case['inside'], case['region']
    out_locked, out_inside, _ = split_bricks(out, case['box'])
    occ_new, occ_old = occupancy(out) & region, occupancy(case['bricks']) & region
    union = (occ_new | occ_old).sum()
    both = len(set(out_inside) & set(inside))
    return {
        'preserved': len(set(out) & set(locked)) / len(locked),
        'connected': bool(result['stable']),
        'region_iou': float((occ_new & occ_old).sum() / union) if union else 1.0,
        'exact_f1': 2 * both / (len(out_inside) + len(inside)) if (out_inside or inside) else 1.0,
        'n_region_bricks': len(out_inside), 'n_orig_region_bricks': len(inside),
        'seconds': result['seconds'], 'n_regenerations': result['n_regenerations'], 'new_text': bricks_to_txt(canonical_order(out_inside)),
    }


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float('nan'), float('nan')
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def summarize(path: str, common_only: bool = False) -> dict:
    rows = [json.loads(line) for line in open(path)]
    if common_only:  # compare every method on exactly the (structure, region) cases that all of them have run
        keys = {}
        for r in rows:
            keys.setdefault(r['method'], set()).add((r['structure_id'], r['mode']))
        common = set.intersection(*keys.values())
        rows = [r for r in rows if (r['structure_id'], r['mode']) in common]
        print(f'common cases across {sorted(keys)}: {len(common)}')
    groups = defaultdict(list)
    for r in rows:
        groups[(r['method'], r['mode'])].append(r)
        groups[(r['method'], 'all')].append(r)
    summary = {}
    header = f'{"method":8s} {"mode":7s} {"n":>4s} {"preserved":>9s} {"connected":>18s} {"region IoU":>11s} {"exact F1":>9s} {"regen":>6s} {"sec":>6s} {"diversity":>9s}'
    print(header)
    for key in sorted(groups):
        g = groups[key]
        conn = sum(r['connected'] for r in g)
        lo, hi = wilson(conn, len(g))
        by_case = defaultdict(list)
        for r in g:  # diversity at voxel level: 1 - IoU of the regions two seeds produced (a different tiling of the same shape is not diverse)
            bricks = parse_bricks(r['new_text'])
            by_case[(r['structure_id'], r['mode'])].append(occupancy(bricks) if bricks else np.zeros((DIM,) * 3, dtype=bool))
        div = []
        for occs in by_case.values():
            for i, a_ in enumerate(occs):
                for b_ in occs[i + 1:]:
                    u = (a_ | b_).sum()
                    div.append(1 - (a_ & b_).sum() / u if u else 0.0)
        row = {'n': len(g), 'preserved': float(np.mean([r['preserved'] for r in g])), 'connected': conn / len(g),
               'connected_ci': [lo, hi], 'region_iou': float(np.mean([r['region_iou'] for r in g])),
               'exact_f1': float(np.mean([r['exact_f1'] for r in g])), 'regen': float(np.mean([r['n_regenerations'] for r in g])),
               'seconds': float(np.mean([r['seconds'] for r in g])), 'diversity': float(np.mean(div)) if div else float('nan')}
        summary['/'.join(key)] = row
        print(f'{key[0]:8s} {key[1]:7s} {row["n"]:4d} {row["preserved"]:9.3f} {100 * row["connected"]:7.1f}% [{100 * lo:4.0f},{100 * hi:4.0f}] '
              f'{row["region_iou"]:11.3f} {row["exact_f1"]:9.3f} {row["regen"]:6.2f} {row["seconds"]:6.1f} {row["diversity"]:9.3f}')
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument('data_dir')
    p.add_argument('out_dir')
    p.add_argument('--v1', default=None)
    p.add_argument('--n', type=int, default=40)
    p.add_argument('--seeds', type=int, default=2)
    p.add_argument('--modes', nargs='+', default=['box', 'part', 'suffix'])
    p.add_argument('--methods', nargs='+', default=['v0', 'v0ft', 'v1', 'full', 'prefix', 'retrieve'])
    p.add_argument('--max_regen', type=int, default=5, help='rollback repairs allowed per trial; a trial still unstable afterwards counts as not connected')
    p.add_argument('--summary-only', action='store_true')
    p.add_argument('--common_only', action='store_true', help='summary over the cases every method has run')
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    trials_path = os.path.join(a.out_dir, 'trials.jsonl')
    if not a.summary_only:
        from brickskin.fill.editor import BrickFillGPT  # imports torch: only when needed
        cases = pick_cases(a.data_dir, a.n, a.modes)
        done = set()
        if os.path.exists(trials_path):
            done = {(r['method'], r['structure_id'], r['mode'], r['seed']) for r in map(json.loads, open(trials_path))}
        print(f'{len(cases)} cases from {a.n} held-out structures; {len(done)} trials already done', flush=True)
        for group in (['retrieve'], ['v0', 'full', 'prefix'], ['v0ft'], ['v1']):
            methods = [m for m in a.methods if m in group]
            if not methods:
                continue
            editors = {}
            if group[0] == 'v0':
                editors['v0'] = BrickFillGPT(use_gurobi=False, mode='v0', max_regenerations=a.max_regen)
            elif group[0] == 'v0ft':
                editors['v0ft'] = BrickFillGPT(model_name=a.v1, use_gurobi=False, mode='v0', max_regenerations=a.max_regen)
            elif group[0] == 'v1':
                editors['v1'] = BrickFillGPT(model_name=a.v1, use_gurobi=False, mode='v1', max_regenerations=a.max_regen)
            else:
                build_retrieval(a.data_dir, {c['category_id'] for c in cases})
            with open(trials_path, 'a') as f:
                for ci, case in enumerate(cases):
                    for method in methods:
                        for seed in range(1 if method == 'retrieve' else a.seeds):  # retrieval is deterministic
                            if (method, case['structure_id'], case['mode'], seed) in done:
                                continue
                            row = score(run_method(method, editors, case, seed), case)
                            if method in ('v0', 'v1', 'v0ft') and row['preserved'] != 1.0:  # the claim 'locked bricks are never changed' must hold per trial
                                raise RuntimeError(f'{method} changed a locked brick in {case["structure_id"]} ({row["preserved"]})')
                            f.write(json.dumps({'method': method, 'object_id': case['object_id'], 'structure_id': case['structure_id'],
                                                'mode': case['mode'], 'seed': seed, **row}) + '\n')
                            f.flush()
                    print(f'  [{",".join(methods)}] case {ci + 1}/{len(cases)}', flush=True)
            del editors
    summary = summarize(trials_path, a.common_only)
    with open(os.path.join(a.out_dir, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=1)


if __name__ == '__main__':
    main()
