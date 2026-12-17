"""Figure: one brick skeleton, re-skinned with different smoothness (sigma) -- from boxy to rounded.

Usage: python -I fig_smoothness_dial.py <dataset_dir> <out_png>
"""
import sys

from brickskin.bricks import occupancy
from brickskin.data import load_structures
from brickskin.render import Cell, render_rows
from brickskin.smooth import SkinConfig, naive_gaussian_mc, smooth_skin, voxel_surface_mesh

WANTED = ['04256520', '03001627', '04379243']  # sofa, chair, table
SIGMAS = (0.4, 0.8, 1.2, 1.6)


def main(data_dir: str, out_png: str):
    chosen, seen = {}, set()
    for s in load_structures(data_dir, 'test'):
        if s.category_id in WANTED and s.category_id not in chosen and s.object_id not in seen and len(s.bricks) > 80:
            seen.add(s.object_id)
            chosen[s.category_id] = s
    rows = []
    for synset in WANTED:
        occ = occupancy(chosen[synset].bricks)
        row = [Cell('brick skeleton', voxel_surface_mesh(occ), smooth=False)]
        for sigma in SIGMAS:
            skin = smooth_skin(occ, SkinConfig(sigma=sigma))
            row.append(Cell(f'our skin, sigma={sigma}', skin.mesh))
        naive = naive_gaussian_mc(occ, sigma=1.0, level=0.5)
        row.append(Cell('naive Gaussian+MC' if len(naive.faces) else 'naive: vanished', naive if len(naive.faces) else voxel_surface_mesh(occ)))
        rows.append(row)
    render_rows(rows, out_png, size=300)
    print('saved', out_png)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
