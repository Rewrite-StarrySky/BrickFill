"""M2 prototype: greedy largest-box part decomposition, shown as coloured voxel parts.

Usage: python -I m2_proto.py <dataset_dir> <out_dir> [n_per_category]
"""
import os
import sys
import time
from collections import defaultdict

import numpy as np
import trimesh

from brickskin.bricks import occupancy
from brickskin.data import load_structures
from brickskin.parts import box_decomposition, connected_parts, part_infos
from brickskin.render import Cell, render_rows
from brickskin.smooth import voxel_surface_mesh

SYNSETS = {'04256520': 'sofa', '03001627': 'chair', '04379243': 'table', '02828884': 'bench', '02958343': 'car',
           '02871439': 'bookshelf', '02818832': 'bed', '03467517': 'guitar', '04530566': 'vessel'}
PALETTE = np.array([[0.90, 0.62, 0.00], [0.34, 0.71, 0.91], [0.00, 0.62, 0.45], [0.94, 0.89, 0.26],
                    [0.00, 0.45, 0.70], [0.84, 0.37, 0.00], [0.80, 0.47, 0.65], [0.55, 0.55, 0.55],
                    [0.55, 0.80, 0.35], [0.70, 0.30, 0.30], [0.35, 0.35, 0.80], [0.85, 0.75, 0.55]])


def parts_cell(labels: np.ndarray, title: str) -> Cell:
    meshes, colors = [], []
    for l in range(1, int(labels.max()) + 1):
        mesh = voxel_surface_mesh(labels == l)
        meshes.append(mesh)
        colors.append(np.tile(PALETTE[(l - 1) % len(PALETTE)], (len(mesh.faces), 1)))
    return Cell(title, trimesh.util.concatenate(meshes), smooth=False, face_colors=np.concatenate(colors))


def main(data_dir: str, out_dir: str, per_cat: int = 2):
    os.makedirs(out_dir, exist_ok=True)
    by_cat, seen = defaultdict(list), set()
    for s in load_structures(data_dir, 'test'):
        if s.object_id in seen:  # every object has two brick layouts with identical voxels: keep one per object
            continue
        seen.add(s.object_id)
        by_cat[s.category_id].append(s)
    rows_a, rows_b = [], []
    for synset, name in SYNSETS.items():
        cells_a, cells_b = [], []
        for s in by_cat[synset][:per_cat]:
            occ = occupancy(s.bricks)
            t0 = time.perf_counter()
            labels = box_decomposition(occ)
            dt = time.perf_counter() - t0
            infos = part_infos(labels)
            shapes = ' '.join('x'.join(map(str, p.shape)) for p in sorted(infos, key=lambda p: -p.volume)[:8])
            print(f'{name:9s} {s.structure_id[:8]} voxels={int(occ.sum()):4d} parts={len(infos):2d} '
                  f'connected={connected_parts(labels)} ({dt:.2f}s)  largest: {shapes}')
            cells_a.append(parts_cell(labels, f'{name} ({len(infos)} parts)'))
            cells_b.append(cells_a[-1])
        rows_a.append(cells_a)
    for i in range(0, len(rows_a), 3):
        render_rows(rows_a[i:i + 3], os.path.join(out_dir, f'parts_{i // 3}_front.png'), azim=35)
        render_rows(rows_a[i:i + 3], os.path.join(out_dir, f'parts_{i // 3}_back.png'), azim=215)
    print('saved to', out_dir)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 2)
