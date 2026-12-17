"""What a 'polyhedral / low-poly' look costs with the current pipeline (skin env, CPU): default skin | 3000 faces flat | 1000 faces flat | 400 faces flat.

Usage (skin env): python -I lowpoly_gallery.py <dataset_dir> <out_png> [--cats chair table ...]
Plain quadric decimation of the default skin (`brickskin.lod.decimate`) rendered with flat shading; no edge-preserving or planarity-aware simplification yet,
so this is the baseline a dedicated low-poly mode has to beat. One structure per requested category (first in the seeded order), not selected by quality."""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from brickskin.bricks import canonical_order, occupancy  # noqa: E402
from brickskin.lod import decimate, deviation  # noqa: E402
from brickskin.render import Cell, render_rows  # noqa: E402
from brickskin.smooth import SkinConfig, is_manifold, smooth_skin  # noqa: E402
from e3_export_many import pick  # noqa: E402
from smooth_gallery import NAMES  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument('data_dir')
    p.add_argument('out_png')
    p.add_argument('--cats', nargs='*', default=['chair', 'table', 'car', 'sofa', 'basket', 'bowl'])
    a = p.parse_args()
    wanted = {k for k, v in NAMES.items() if v in a.cats}
    seen, rows = set(), []
    for s in pick(a.data_dir, 2000):
        if s.category_id not in wanted or s.category_id in seen:
            continue
        seen.add(s.category_id)
        occ = occupancy(canonical_order(s.bricks))
        skin = smooth_skin(occ, SkinConfig(tube=0.3)).mesh
        row = [Cell(f'{NAMES[s.category_id]}: default skin ({len(skin.faces)} faces)', skin)]
        for target in (3000, 1000, 400):
            low = decimate(skin, target)
            d = deviation(low, skin, n=1500)
            row.append(Cell(f'{len(low.faces)} faces, flat (closed={low.is_watertight and is_manifold(low)}, dev {d["hausdorff"]:.2f})', low, smooth=False))
        rows.append(row)
        print(NAMES[s.category_id], [len(c.mesh.faces) for c in row], flush=True)
        if len(seen) == len(wanted):
            break
    render_rows(rows, a.out_png, size=310)
    print('saved', a.out_png)


if __name__ == '__main__':
    main()
