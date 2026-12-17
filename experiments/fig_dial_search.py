"""Tube-constrained mesh smoothing: does a bounded vertex displacement smooth the stair-stepped rims, and is it a real
'boxy -> rounded' dial? Usage: python -I fig_dial_search.py <dataset_dir> <out_png>"""
import sys

from brickskin.bricks import occupancy
from brickskin.data import load_structures
from brickskin.metrics import proxy_metrics
from brickskin.render import Cell, render_rows
from brickskin.smooth import SkinConfig, smooth_skin, voxel_surface_mesh

BASE = dict(upsample=5, remove_cavities=False)
SETTINGS = [('MC skin (tube 0)', dict(BASE)),
            ('tube 0.15', dict(BASE, tube=0.15)),
            ('tube 0.30', dict(BASE, tube=0.30)),
            ('tube 0.45', dict(BASE, tube=0.45)),
            ('tube 0.60', dict(BASE, tube=0.60))]


def pick(data_dir: str):
    wanted = {'04379243': 'table', '02958343': 'car', '04530566': 'vessel', '04256520': 'sofa'}
    chosen, seen = {}, set()
    for s in load_structures(data_dir, 'test'):
        if s.category_id in wanted and s.category_id not in chosen and s.object_id not in seen and len(s.bricks) > 100:
            seen.add(s.object_id)
            chosen[s.category_id] = s
    return [(wanted[k], chosen[k]) for k in wanted]


def main(data_dir: str, out_png: str):
    rows = []
    print(f'{"shape":8s} {"setting":20s} {"IoU":>6s} {"centres lost":>12s} {"thin surv.":>10s} {"vol ratio":>9s} {"closed+manifold":>16s}')
    for name, s in pick(data_dir):
        occ = occupancy(s.bricks)
        row = [Cell(f'{name}: voxels', voxel_surface_mesh(occ), smooth=False)]
        for label, kw in SETTINGS:
            res = smooth_skin(occ, SkinConfig(**kw))
            m = proxy_metrics(res.mesh, occ)
            ok = res.info['watertight'] and res.info['manifold']
            print(f'{name:8s} {label:20s} {m["iou"]:6.3f} {100 * m["miss_rate"]:11.2f}% {100 * m["thin_survival"]:9.1f}% {res.info["volume_ratio"]:9.3f} {str(ok):>16s}')
            row.append(Cell(label, res.mesh))
        rows.append(row)
    render_rows(rows, out_png, size=270)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
