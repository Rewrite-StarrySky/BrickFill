"""M3 prototype: export part-structured assets to GLB and re-read them with independent libraries.

Usage: python -I m3_export_test.py <dataset_dir> <out_dir>
"""
import os
import sys
from collections import defaultdict

import numpy as np
import trimesh
from pygltflib import GLTF2

from brickskin.bricks import occupancy
from brickskin.data import load_structures
from brickskin.export_gltf import PALETTE, export_asset
from brickskin.parts import box_decomposition
from brickskin.render import Cell, render_rows

WANTED = {'04256520': 'sofa', '03001627': 'chair', '04379243': 'table'}


def print_tree(gltf: GLTF2, index: int, depth: int = 0) -> None:
    node = gltf.nodes[index]
    kind = f'mesh#{node.mesh}' if node.mesh is not None else 'empty'
    pos = '' if node.translation is None else ' @(' + ', '.join(f'{v:.2f}' for v in node.translation) + ')'
    print('    ' + '  ' * depth + f'- {node.name} [{kind}]{pos}')
    for child in node.children or []:
        print_tree(gltf, child, depth + 1)


def main(data_dir: str, out_dir: str):
    chosen, seen = {}, set()
    for s in load_structures(data_dir, 'test'):
        if s.category_id in WANTED and s.category_id not in chosen and s.object_id not in seen:
            seen.add(s.object_id)
            chosen[s.category_id] = s
    rows = []
    for synset, s in chosen.items():
        name = f'{WANTED[synset]}_{s.structure_id[:8]}'
        occ = occupancy(s.bricks)
        labels = box_decomposition(occ)
        rep = export_asset(os.path.join(out_dir, name), name, occ, labels, s.bricks)
        print(f'\n== {name}: {rep["parts"]} parts, {rep["sockets"]} sockets, all closed={rep["all_parts_closed"]}, '
              f'tiling error={rep["tiling_error"]:.2e}, triangles parts/baked = {rep["triangles_parts"]}/{rep["triangles_baked"]}')

        gltf = GLTF2().load(rep['files'][0])
        print(f'   re-read with pygltflib: {len(gltf.nodes)} nodes, {len(gltf.meshes)} meshes, {len(gltf.materials)} materials; hierarchy:')
        for root in gltf.scenes[gltf.scene or 0].nodes:
            print_tree(gltf, root)
        scene = trimesh.load(rep['files'][0])
        meshes = list(scene.geometry.values())
        print(f'   re-read with trimesh: {len(meshes)} meshes, watertight={all(m.is_watertight for m in meshes)}, '
              f'total volume={sum(m.volume for m in meshes):.6f} m^3, extents={np.round(scene.extents, 3)} m')
        baked = trimesh.load(rep['files'][1])
        bm = list(baked.geometry.values())[0]
        print(f'   baked single mesh: {len(bm.faces)} triangles, watertight={bm.is_watertight}')

        meshes_by_label, colors = [], []
        for label, m in rep['parts_meshes'].items():
            meshes_by_label.append(m)
            colors.append(np.tile(PALETTE[(label - 1) % len(PALETTE)], (len(m.faces), 1)))
        rows.append([Cell(f'{name}: {rep["parts"]} carved smooth parts', trimesh.util.concatenate(meshes_by_label),
                          face_colors=np.concatenate(colors)),
                     Cell('baked single mesh', rep['skin'].mesh)])
    render_rows(rows, os.path.join(out_dir, 'assets_preview.png'), size=380)
    print('\npreview:', os.path.join(out_dir, 'assets_preview.png'))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
