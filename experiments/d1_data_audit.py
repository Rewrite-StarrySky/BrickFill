"""Day-1 audit of StableText2Brick.

Usage: python -I d1_data_audit.py <dataset_dir> <out_json>

Answers the open questions in the plan before any modelling:
  1. In which order are the bricks listed inside a structure (needed for forced decoding / FIM data)?
  2. What do `stability_scores` mean (card vs. upstream code disagree)?
  3. Are structures solid or 1-voxel hollow shells (matters for smoothing)?
  4. How common are thin (1-voxel) features that naive smoothing would erode?
"""
import glob
import json
import re
import sys
from collections import Counter

import numpy as np
import pyarrow.parquet as pq
from scipy import ndimage as ndi

DIM = 20
BRICK_RE = re.compile(r'(\d+)x(\d+) \((\d+),(\d+),(\d+)\)')
CROSS = ndi.generate_binary_structure(3, 1)  # 6-neighbourhood


def parse(text: str) -> list[tuple[int, int, int, int, int]]:
    """-> [(h, w, x, y, z)]"""
    return [tuple(map(int, m)) for m in BRICK_RE.findall(text)]


def occupancy(bricks) -> np.ndarray:
    occ = np.zeros((DIM, DIM, DIM), dtype=np.int16)
    for h, w, x, y, z in bricks:
        occ[x:x + h, y:y + w, z] += 1
    return occ


def run_lengths(occ: np.ndarray) -> np.ndarray:
    """Per occupied voxel: length of the contiguous occupied run through it along each axis. -> [3, X, Y, Z]"""
    out = np.zeros((3,) + occ.shape, dtype=np.int16)
    for axis in range(3):
        structure = np.zeros((3, 3, 3), dtype=bool)
        idx = [1, 1, 1]
        for d in (0, 1, 2):
            idx[axis] = d
            structure[tuple(idx)] = True
        labels, n = ndi.label(occ, structure=structure)
        counts = np.bincount(labels.ravel())
        counts[0] = 0
        out[axis] = counts[labels]
    return out


def order_stats(bricks_list):
    keys = {
        'z,x,y': lambda b: (b[4], b[2], b[3]),
        'z,y,x': lambda b: (b[4], b[3], b[2]),
        'x,y,z': lambda b: (b[2], b[3], b[4]),
        'y,x,z': lambda b: (b[3], b[2], b[4]),
    }
    res = {k: 0 for k in keys}
    z_mono = 0
    n = 0
    for bricks in bricks_list:
        if len(bricks) < 2:
            continue
        n += 1
        z_mono += all(bricks[i][4] <= bricks[i + 1][4] for i in range(len(bricks) - 1))
        for name, fn in keys.items():
            ks = [fn(b) for b in bricks]
            res[name] += all(ks[i] < ks[i + 1] for i in range(len(ks) - 1))
    return {'n_structures': n, 'z_non_decreasing': z_mono / n, **{f'sorted_by_{k}': v / n for k, v in res.items()}}


def main(data_dir: str, out_path: str):
    files = sorted(glob.glob(f'{data_dir}/data/*.parquet'))
    light = [pq.read_table(f, columns=['structure_id', 'object_id', 'category_id', 'bricks']).to_pandas() for f in files]
    n_rows = sum(len(t) for t in light)
    print(f'{len(files)} shards, {n_rows} rows')

    bricks_all = [parse(t) for df in light for t in df['bricks']]
    cats = Counter(c for df in light for c in df['category_id'])
    n_bricks = np.array([len(b) for b in bricks_all])
    report = {
        'n_rows': n_rows,
        'n_categories': len(cats),
        'category_counts_top': cats.most_common(30),
        'n_bricks': {'mean': float(n_bricks.mean()), 'median': float(np.median(n_bricks)),
                     'p95': float(np.percentile(n_bricks, 95)), 'max': int(n_bricks.max()), 'min': int(n_bricks.min())},
        'order': order_stats(bricks_all),
    }
    print('n_bricks', report['n_bricks'])
    print('order', report['order'])

    # ---- geometry statistics on a random sample
    rng = np.random.default_rng(0)
    sample = rng.choice(len(bricks_all), size=min(6000, len(bricks_all)), replace=False)
    interior_frac, thin1, thin2, extents, touch, vol, overlaps, z0 = [], [], [], [], [], [], 0, []
    for i in sample:
        occ = occupancy(bricks_all[i])
        overlaps += int((occ > 1).any())
        o = occ > 0
        vol.append(o.sum())
        inner = ndi.binary_erosion(o, structure=CROSS, border_value=0)
        interior_frac.append(inner.sum() / o.sum())
        rl = run_lengths(o)
        thin_any = ((rl == 1) & o).any(axis=0)  # run length 1 along at least one axis
        thin_two = (((rl == 1) & o).sum(axis=0) >= 2)  # rod-like: thin along >= 2 axes
        thin1.append(thin_any.sum() / o.sum())
        thin2.append(thin_two.sum() / o.sum())
        xs, ys, zs = np.where(o)
        extents.append((np.ptp(xs) + 1, np.ptp(ys) + 1, np.ptp(zs) + 1))
        touch.append(int(max(extents[-1][:2]) == DIM))
        z0.append(int(o[:, :, 0].sum()))
    extents = np.array(extents)
    report['geometry_sample'] = {
        'n': len(sample), 'structures_with_overlapping_bricks': overlaps,
        'occupied_voxels_mean': float(np.mean(vol)),
        'interior_fraction_mean': float(np.mean(interior_frac)),
        'interior_fraction_median': float(np.median(interior_frac)),
        'share_structures_interior_lt_5pct': float(np.mean(np.array(interior_frac) < 0.05)),
        'thin_voxel_fraction_any_axis_mean': float(np.mean(thin1)),
        'rod_like_voxel_fraction_mean': float(np.mean(thin2)),
        'share_structures_with_rodlike_voxels': float(np.mean(np.array(thin2) > 0)),
        'extent_xyz_mean': extents.mean(axis=0).tolist(),
        'share_longest_horizontal_extent_eq_20': float(np.mean(touch)),
        'ground_footprint_voxels_mean': float(np.mean(z0)),
    }
    print('geometry', json.dumps(report['geometry_sample'], indent=1))

    # ---- stability_scores semantics on the test shard
    test_file = [f for f in files if 'test' in f][0]
    t = pq.read_table(test_file, columns=['bricks', 'stability_scores'])
    sem = {'empty_vals': [], 'occ_min': [], 'occ_max': [], 'occ_eq0': [], 'occ_ge1': [], 'empty_eq1': []}
    bricks_t = [parse(x) for x in t.column('bricks').to_pylist()]
    scores_col = t.column('stability_scores')
    for i in range(min(1500, len(bricks_t))):
        s = np.array(scores_col[i].as_py(), dtype=np.float32)
        occ = occupancy(bricks_t[i]) > 0
        if s.shape != (DIM, DIM, DIM):
            report['stability_scores_shape_seen'] = list(s.shape)
            continue
        sem['empty_vals'].append(float(s[~occ].mean()))
        sem['empty_eq1'].append(float((s[~occ] == 1).mean()))
        sem['occ_min'].append(float(s[occ].min()))
        sem['occ_max'].append(float(s[occ].max()))
        sem['occ_eq0'].append(float((s[occ] == 0).mean()))
        sem['occ_ge1'].append(float((s[occ] >= 1).mean()))
    report['stability_scores_semantics'] = {k: {'mean': float(np.mean(v)), 'min': float(np.min(v)), 'max': float(np.max(v))}
                                            for k, v in sem.items() if v}
    print('stability semantics', json.dumps(report['stability_scores_semantics'], indent=1))

    with open(out_path, 'w') as f:
        json.dump(report, f, indent=1, default=str)
    print('saved', out_path)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
