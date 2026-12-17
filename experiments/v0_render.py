"""Render V0 smoke-test results: original | same-caption edit | swapped-caption edit. Locked bricks are grey-blue, bricks in the
editable region are orange. Usage (skin env): python -I v0_render.py <v0_out_dir> <out_png>"""
import glob
import os
import sys

import numpy as np
import trimesh

from brickskin.bricks import occupancy, parse_bricks
from brickskin.fill.region import split_bricks
from brickskin.render import Cell, render_rows
from brickskin.smooth import voxel_surface_mesh

LOCKED, REGION = np.array([0.55, 0.68, 0.88]), np.array([0.93, 0.55, 0.12])


def colored(locked, region_bricks, title) -> Cell:
    meshes, colors = [], []
    for bricks, color in ((locked, LOCKED), (region_bricks, REGION)):
        if bricks:
            mesh = voxel_surface_mesh(occupancy(bricks))
            meshes.append(mesh)
            colors.append(np.tile(color, (len(mesh.faces), 1)))
    return Cell(title, trimesh.util.concatenate(meshes), smooth=False, face_colors=np.concatenate(colors))


def main(out_dir: str, out_png: str):
    rows = []
    for orig_path in sorted(glob.glob(os.path.join(out_dir, '*_original.txt'))):
        prefix = orig_path[:-len('_original.txt')]
        original = parse_bricks(open(orig_path).read())
        box = np.load(prefix + '_box.npy')
        locked, inside, _ = split_bricks(original, box)
        row = [colored(locked, inside, f'{os.path.basename(prefix)}: original ({len(inside)} region bricks)')]
        for tag in ('same_caption', 'swapped_caption'):
            edited = parse_bricks(open(f'{prefix}_{tag}.txt').read())
            keep = set(locked)
            row.append(colored(locked, [b for b in edited if b not in keep], f'{tag}'))
        rows.append(row)
    render_rows(rows, out_png, size=330, azim=35)
    print('saved', out_png)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
