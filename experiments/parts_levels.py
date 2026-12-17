"""Fine vs coarse part level on held-out assets (skin env, CPU): geometric proxies and a side-by-side figure.

Usage (skin env): python -I parts_levels.py <dataset_dir> <out_png> [--n 40] [--show 6]
The first `n` unique test objects of the seeded order (not selected); the figure shows the first `show` of them, fine parts on the left and coarse parts on the right.
Proxies describe how irregular the parts are (part count, bounding-box fill, share of voxels in near-box parts, role tags); they are NOT a measure of semantic correctness (E2)."""
import argparse
import os
import statistics as st
import sys

import numpy as np
import trimesh

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from brickskin.bricks import canonical_order, occupancy  # noqa: E402
from brickskin.carve import carve_parts  # noqa: E402
from brickskin.export_gltf import PALETTE  # noqa: E402
from brickskin.parts import part_infos  # noqa: E402
from brickskin.physics import initial_brick_parts, labels_from_bricks  # noqa: E402
from brickskin.render import Cell, render_rows  # noqa: E402
from brickskin.roles import part_roles  # noqa: E402
from brickskin.smooth import SkinConfig, smooth_skin  # noqa: E402
from e3_export_many import pick  # noqa: E402

NAMES = {'03001627': 'chair', '04379243': 'table', '04256520': 'sofa', '02958343': 'car', '02828884': 'bench', '02818832': 'bed', '04468005': 'train',
         '02924116': 'bus', '02871439': 'bookshelf', '04530566': 'boat'}


def proxies(labels: np.ndarray) -> dict:
    infos = part_infos(labels)
    fills = [p.volume / float(np.prod(p.shape)) for p in infos]
    total = sum(p.volume for p in infos)
    roles = part_roles(labels)
    return {'parts': len(infos), 'fill_median': st.median(fills), 'boxlike_share': sum(p.volume for p, f in zip(infos, fills) if f >= 0.85) / total,
            'role_share': sum(1 for p in infos if roles.get(p.label, 'part') != 'part') / len(infos),
            'smallest_share': min(p.volume for p in infos) / total, 'legs': sum(1 for p in infos if roles.get(p.label) == 'leg')}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('data_dir')
    p.add_argument('out_png')
    p.add_argument('--n', type=int, default=40)
    p.add_argument('--show', type=int, default=6)
    a = p.parse_args()
    rows, stats = [], {'fine': [], 'coarse': []}
    for k, s in enumerate(pick(a.data_dir, a.n)):
        bricks = canonical_order(s.bricks)
        cells = []
        for level in ('fine', 'coarse'):
            labels = labels_from_bricks(bricks, initial_brick_parts(bricks, level))
            stats[level].append(proxies(labels))
            if k < a.show:
                skin = smooth_skin(occupancy(bricks), SkinConfig()).mesh
                parts = carve_parts(skin, labels)
                pm = trimesh.util.concatenate(list(parts.values()))
                cols = np.concatenate([np.tile(PALETTE[(l - 1) % len(PALETTE)], (len(m.faces), 1)) for l, m in parts.items()])
                cells.append(Cell(f'{NAMES.get(s.category_id, s.category_id)} | {level}: {len(parts)} parts', pm, face_colors=cols))
        if cells:
            rows.append(cells)
    for level in ('fine', 'coarse'):
        r = stats[level]
        print(f'{level:6s} n={len(r)} | parts median {st.median(x["parts"] for x in r):.1f} (p90 {sorted(x["parts"] for x in r)[int(0.9 * len(r))]}) | '
              f'part fill median {st.median(x["fill_median"] for x in r):.2f} | voxels in near-box parts median {100 * st.median(x["boxlike_share"] for x in r):.0f}% | '
              f'parts with a role median {100 * st.median(x["role_share"] for x in r):.0f}% | smallest part median {100 * st.median(x["smallest_share"] for x in r):.1f}% of the object | leg parts median {st.median(x["legs"] for x in r):.0f} (total {sum(x["legs"] for x in r)})')
    render_rows(rows, a.out_png, size=300)
    print('saved', a.out_png)


if __name__ == '__main__':
    main()
