"""Summary table of E1. Usage: python -I e1_summary.py <e1_metrics.csv>"""
import sys

import numpy as np
import pandas as pd

ORDER = ['voxels', 'gauss_mc05', 'gauss_mc_vol07', 'gauss_mc_oracle', 'ours_tube0', 'ours_tube015', 'ours',
         'ours_tube045', 'ours_tube060', 'ours_nopin', 'ours_margin005', 'ours_filled']


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float('nan'), float('nan')
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def main(path: str):
    df = pd.read_csv(path)
    n_obj = df['object_id'].nunique()
    print(f'{n_obj} unique objects\n')
    rows = []
    for method in ORDER:
        d = df[df['method'] == method]
        if d.empty:
            continue
        n = len(d)
        ok_topo = (d['watertight'].fillna(False).astype(bool) & d['manifold'].fillna(False).astype(bool) & (d['n_components'].fillna(0) >= 1))
        lo, hi = wilson(int(ok_topo.sum()), n)
        rows.append({
            'method': method,
            'closed+manifold %': f'{100 * ok_topo.mean():.1f} [{100 * lo:.1f},{100 * hi:.1f}]',
            'vanished %': f'{100 * d["vanished"].fillna(True).astype(bool).mean():.1f}',
            'IoU vs voxels': f'{d["iou"].mean():.3f}',
            'occupied centres lost %': f'{100 * d["miss_rate"].mean():.2f}',
            'empty centres inside %': f'{100 * d["spill_rate"].mean():.2f}',
            'thin survival %': f'{100 * d["thin_survival"].mean():.1f}',
            'median |vol ratio-1|': f'{(d["volume_ratio"] - 1).abs().median():.3f}',
            'median COM drift (vox)': f'{d["com_drift"].median():.3f}',
            'median faces': f'{d["n_faces"].median():.0f}',
            'median ms': f'{1000 * d["seconds"].median():.0f}',
            'axis-aligned area %': f'{100 * d["axis_aligned_area"].mean():.1f}',
        })
    print(pd.DataFrame(rows).to_string(index=False))
    fails = df[df['failed'].fillna(False).astype(bool)]
    if len(fails):
        print('\ncrashes:', fails.groupby('method').size().to_dict())


if __name__ == '__main__':
    main(sys.argv[1])
