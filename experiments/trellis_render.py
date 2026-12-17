"""Detail-layer probe, step 3 (skin env): side-by-side render of our skin, TRELLIS conditioned on the brick skeleton, and free TRELLIS.

Usage: python -I trellis_render.py <prep_dir> <probe_dir> <out_png>
"""
import os
import sys

import numpy as np
import trimesh

from brickskin.render import Cell, render_rows

MAX_FACES = 60000


def load_npz(path: str) -> trimesh.Trimesh:
    d = np.load(path)
    mesh = trimesh.Trimesh(d['vertices'], d['faces'], process=True)
    if len(mesh.faces) > MAX_FACES:
        mesh = mesh.simplify_quadric_decimation(face_count=MAX_FACES)
    return mesh


def main(prep_dir: str, probe_dir: str, out_png: str):
    rows = []
    for name in sorted(os.listdir(probe_dir)):
        cond, free = os.path.join(probe_dir, name, 'conditioned.npz'), os.path.join(probe_dir, name, 'free.npz')
        skin = os.path.join(prep_dir, name, 'skin_unit.ply')
        if not (os.path.exists(cond) and os.path.exists(skin)):
            continue
        row = [Cell(f'{name}: our skin (from bricks)', trimesh.load(skin)),
               Cell('TRELLIS on the brick skeleton', load_npz(cond), color=(0.88, 0.70, 0.45))]
        if os.path.exists(free):
            row.append(Cell('TRELLIS free (no skeleton)', load_npz(free), color=(0.60, 0.80, 0.62)))
        rows.append(row)
    render_rows(rows, out_png, size=360)
    print('saved', out_png)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3])
