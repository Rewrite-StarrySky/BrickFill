"""Showcase: brick skeleton -> smooth skins (faithful / default / organic) -> carved parts; also exports GLB assets.
Usage: python -I showcase.py <dataset_dir> <out_dir>"""
import os
import sys

import numpy as np
import trimesh

from brickskin.bricks import occupancy
from brickskin.data import load_structures
from brickskin.export_gltf import PALETTE, export_asset
from brickskin.parts import box_decomposition
from brickskin.render import Cell, render_rows
from brickskin.smooth import SkinConfig, smooth_skin, voxel_surface_mesh

WANTED = [('04256520', 'sofa', 110), ('03001627', 'armchair', 150), ('04379243', 'round table', 120), ('02958343', 'car', 120)]


def pick(data_dir):
    chosen, seen = {}, set()
    for s in load_structures(data_dir, 'test'):
        for synset, name, min_bricks in WANTED:
            if s.category_id == synset and synset not in chosen and s.object_id not in seen and len(s.bricks) >= min_bricks:
                seen.add(s.object_id)
                chosen[synset] = (name, s)
    return [chosen[w[0]] for w in WANTED]


def main(data_dir: str, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for name, s in pick(data_dir):
        occ = occupancy(s.bricks)
        row = [Cell(f'{name}: brick skeleton', voxel_surface_mesh(occ), smooth=False)]
        for label, tau in (('smooth: faithful (tube 0.15)', 0.15), ('smooth: default (tube 0.3)', 0.3), ('smooth: organic (tube 0.6)', 0.6)):
            row.append(Cell(label, smooth_skin(occ, SkinConfig(tube=tau)).mesh))
        labels = box_decomposition(occ)
        rep = export_asset(os.path.join(out_dir, 'assets', f'{name.replace(" ", "_")}_{s.structure_id[:8]}'),
                           f'{name.replace(" ", "_")}_{s.structure_id[:8]}', occ, labels, s.bricks, SkinConfig(tube=0.3))
        meshes = list(rep['parts_meshes'].values())
        colors = [np.tile(PALETTE[(l - 1) % len(PALETTE)], (len(m.faces), 1)) for l, m in rep['parts_meshes'].items()]
        row.append(Cell(f'editable parts ({rep["parts"]} meshes)', trimesh.util.concatenate(meshes), face_colors=np.concatenate(colors)))
        rows.append(row)
        print(f'{name}: {rep["parts"]} parts, closed={rep["all_parts_closed"]}, tiling error {rep["tiling_error"]:.1e}, files: {os.path.basename(rep["files"][0])}')
    render_rows(rows, os.path.join(out_dir, 'showcase_smooth.png'), size=330)
    print('saved', os.path.join(out_dir, 'showcase_smooth.png'))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
