"""LOD test: decimate default skins to 8000 / 3000 / 1000 faces and measure watertightness, voxel-centre fidelity, deviation.
Usage: python -I lod_test.py <dataset_dir> <out_png> [n_objects]"""
import sys
import time

import numpy as np

from brickskin.bricks import occupancy
from brickskin.data import load_structures
from brickskin.lod import decimate, deviation
from brickskin.metrics import proxy_metrics
from brickskin.render import Cell, render_rows
from brickskin.smooth import SkinConfig, is_manifold, smooth_skin

TARGETS = (8000, 3000, 1000)


def main(data_dir: str, out_png: str, n: int = 40):
    seen, structures = set(), []
    for s in load_structures(data_dir, 'test'):
        if s.object_id not in seen and len(s.bricks) >= 90:
            seen.add(s.object_id)
            structures.append(s)
        if len(structures) >= n:
            break
    stats = {t: [] for t in TARGETS}
    gallery = None
    for k, s in enumerate(structures):
        occ = occupancy(s.bricks)
        skin = smooth_skin(occ, SkinConfig(remove_cavities=True)).mesh
        row = [Cell(f'LOD0 {len(skin.faces)} faces', skin)]
        for t in TARGETS:
            t0 = time.perf_counter()
            low = decimate(skin, t)
            dt = time.perf_counter() - t0
            m = proxy_metrics(low, occ)
            dev = deviation(low, skin, n=1500)
            stats[t].append((len(low.faces), low.is_watertight and is_manifold(low), m['miss_rate'], dev['hausdorff'], dev['coarse_to_fine_mean'], dt))
            row.append(Cell(f'LOD {len(low.faces)} faces', low))
        if k == 0 or (gallery is None and s.category_id == '04256520'):
            gallery = [row]
    print(f'{len(structures)} objects (unique, >= 90 bricks)')
    print(f'{"target":>7s} {"median faces":>12s} {"closed+manifold":>16s} {"centres lost (mean)":>20s} {"Hausdorff median / p95":>24s} {"mean dev":>9s} {"sec":>6s}')
    for t in TARGETS:
        a = np.array(stats[t], dtype=float)
        print(f'{t:7d} {np.median(a[:, 0]):12.0f} {100 * a[:, 1].mean():15.0f}% {100 * a[:, 2].mean():19.2f}% '
              f'{np.median(a[:, 3]):12.3f} / {np.percentile(a[:, 3], 95):<9.3f} {a[:, 4].mean():9.3f} {a[:, 5].mean():6.2f}')
    render_rows(gallery, out_png, size=320)
    print('saved', out_png)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 40)
