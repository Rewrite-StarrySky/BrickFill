"""M1 prototype: raw voxels vs naive Gaussian+MC vs our constrained skin on a few test structures.

Usage: python -I m1_proto.py <dataset_dir> <out_dir> [n_per_category]
"""
import json
import os
import sys
import time
from collections import defaultdict

from brickskin.bricks import occupancy
from brickskin.data import load_structures
from brickskin.render import Cell, render_rows
from brickskin.smooth import SkinConfig, mesh_report, naive_gaussian_mc, smooth_skin, voxel_surface_mesh

SYNSETS = {'03001627': 'chair', '04256520': 'sofa', '04379243': 'table', '02958343': 'car', '02828884': 'bench',
           '02871439': 'bookshelf', '03467517': 'guitar', '04530566': 'vessel', '02818832': 'bed'}


def main(data_dir: str, out_dir: str, per_cat: int = 1):
    os.makedirs(out_dir, exist_ok=True)
    structures = load_structures(data_dir, 'test')
    by_cat = defaultdict(list)
    for s in structures:
        by_cat[s.category_id].append(s)
    print('test structures per category:', {SYNSETS.get(k, k): len(v) for k, v in sorted(by_cat.items())})

    rows, table = [], []
    for synset, name in SYNSETS.items():
        for s in by_cat.get(synset, [])[:per_cat]:
            occ = occupancy(s.bricks)
            n_vox = int(occ.sum())
            t0 = time.perf_counter()
            vox = voxel_surface_mesh(occ)
            t_vox = time.perf_counter() - t0
            t0 = time.perf_counter()
            naive = naive_gaussian_mc(occ, sigma=1.0)
            t_naive = time.perf_counter() - t0
            t0 = time.perf_counter()
            ours = smooth_skin(occ, SkinConfig())
            t_ours = time.perf_counter() - t0
            for method, mesh, dt in (('voxels', vox, t_vox), ('gauss+MC', naive, t_naive), ('ours', ours.mesh, t_ours)):
                rep = mesh_report(mesh, n_vox) if len(mesh.faces) else {'n_faces': 0, 'vanished': True}
                table.append({'structure': s.structure_id[:8], 'category': name, 'method': method, 'seconds': round(dt, 3),
                              'n_voxels': n_vox, **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in rep.items()}})
            if not len(naive.faces):
                print(f'  !! {name}: naive Gaussian+MC (level 0.5) lost the whole object')
                naive = vox  # keep the gallery rectangular; the title says what happened
            rows.append([Cell(f'{name}: voxels', vox, smooth=False),
                         Cell('naive Gaussian+MC' if len(naive.faces) != len(vox.faces) else 'naive G+MC: VANISHED (voxels shown)',
                              naive, smooth=len(naive.faces) != len(vox.faces)),
                         Cell(f'ours (iso={ours.iso:+.2f})', ours.mesh)])
            print(f'{name:9s} {s.structure_id[:8]}  voxels={n_vox:4d}  ours: {ours.info["n_faces"]} faces, '
                  f'watertight={ours.info["watertight"]} manifold={ours.info["manifold"]} '
                  f'components={ours.info["n_components"]} vol_ratio={ours.info["volume_ratio"]:.3f}  ({t_ours:.2f}s)')
    for i in range(0, len(rows), 3):
        render_rows(rows[i:i + 3], os.path.join(out_dir, f'gallery_{i // 3}.png'))
    with open(os.path.join(out_dir, 'm1_proto_table.json'), 'w') as f:
        json.dump(table, f, indent=1)
    print('saved galleries and table to', out_dir)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 1)
