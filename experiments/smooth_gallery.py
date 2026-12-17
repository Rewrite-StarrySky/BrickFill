"""Gallery of the current smooth assets (skin env, CPU): blocky bricks | faithful skin | default skin | rounder skin | carved parts.

Usage (skin env): python -I smooth_gallery.py <dataset_dir> <out_png> [--rows 6] [--seed 0] [--cats chair basket ...] [--compact]
One structure per category (first in a seeded permutation of unique test objects with >= 60 bricks), so the rows show different kinds of object, not
the best ones. Skins use the default pipeline; 'rounder' only raises the displacement bound `tube` (the boxy -> round dial); parts are the carved,
closed part solids of `export_asset`'s decomposition (each part its own colour)."""
import argparse
import os
import sys

import numpy as np
import trimesh

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from brickskin.bricks import canonical_order, occupancy  # noqa: E402
from brickskin.carve import carve_parts  # noqa: E402
from brickskin.export_gltf import PALETTE  # noqa: E402
from brickskin.physics import initial_brick_parts, labels_from_bricks  # noqa: E402
from brickskin.render import Cell, render_rows  # noqa: E402
from brickskin.smooth import SkinConfig, smooth_skin, voxel_surface_mesh  # noqa: E402
from e3_export_many import pick  # noqa: E402

NAMES = {'02801938': 'basket', '02818832': 'bed', '02828884': 'bench', '02843684': 'birdhouse', '02871439': 'bookshelf', '02876657': 'bottle',
         '02880940': 'bowl', '02924116': 'bus', '02942699': 'camera', '02958343': 'car', '03001627': 'chair', '03467517': 'guitar',
         '03593526': 'jar', '03797390': 'mug', '03928116': 'piano', '03991062': 'pot', '04256520': 'sofa', '04379243': 'table',
         '04460130': 'tower', '04468005': 'train', '04530566': 'watercraft'}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('data_dir')
    p.add_argument('out_png')
    p.add_argument('--rows', type=int, default=6)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--cats', nargs='*', default=None, help='category names to show (default: the first categories met)')
    p.add_argument('--compact', action='store_true', help='four columns: bricks | default | rounder | parts')
    a = p.parse_args()
    wanted = {k for k, v in NAMES.items() if a.cats and v in a.cats}
    seen, chosen = set(), []
    for s in pick(a.data_dir, 2000, seed=a.seed):
        if a.cats and s.category_id not in wanted:
            continue
        if s.category_id not in seen and s.category_id in NAMES:
            seen.add(s.category_id)
            chosen.append(s)
        if len(chosen) >= (len(wanted) if a.cats else a.rows):
            break
    rows = []
    for s in chosen:
        bricks = canonical_order(s.bricks)
        occ = occupancy(bricks)
        label = NAMES[s.category_id]
        blocky = voxel_surface_mesh(occ)
        faithful = smooth_skin(occ, SkinConfig(tube=0.15)).mesh
        default = smooth_skin(occ, SkinConfig(tube=0.3)).mesh
        rounder = smooth_skin(occ, SkinConfig(tube=0.6)).mesh
        labels = labels_from_bricks(bricks, initial_brick_parts(bricks))
        parts = carve_parts(default, labels)
        pm = trimesh.util.concatenate(list(parts.values()))
        colours = np.concatenate([np.tile(PALETTE[(k - 1) % len(PALETTE)], (len(m.faces), 1)) for k, m in parts.items()])
        cells = [Cell(f'{label}: bricks ({len(bricks)})', blocky, smooth=False), Cell('faithful skin (tube 0.15)', faithful),
                 Cell('default skin (tube 0.3)', default), Cell('rounder (tube 0.6)', rounder), Cell(f'carved parts ({len(parts)})', pm, face_colors=colours)]
        rows.append([cells[0], cells[2], cells[3], cells[4]] if a.compact else cells)
        print(label, s.structure_id[:8], 'bricks', len(bricks), 'skin triangles', len(default.faces), 'parts', len(parts), flush=True)
    render_rows(rows, a.out_png, size=310)
    print('saved', a.out_png)


if __name__ == '__main__':
    main()
