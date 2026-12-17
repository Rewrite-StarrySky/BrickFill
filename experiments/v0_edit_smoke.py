"""V0 smoke test: regenerate a region of real test structures with the released BrickGPT weights (training-free BrickFill).

Usage (gen env): python -I v0_edit_smoke.py <dataset_dir> <out_dir> [n_structures] [category_synset]
Checks, per edit: locked bricks verbatim, new bricks inside the region, no collisions, canonical order; reports how much of the
removed region the model re-creates (voxel IoU inside the region) with the original caption, and with a different caption.
"""
import json
import os
import sys
import time

import numpy as np

from brickskin.bricks import Brick, bricks_to_txt, canonical_order, occupancy
from brickskin.data import load_structures
from brickskin.fill.editor import BrickFillGPT
from brickskin.fill.region import split_bricks


def top_box(bricks: list[Brick], fraction: float = 0.4) -> np.ndarray:
    occ = occupancy(bricks)
    height = int(np.argwhere(occ)[:, 2].max()) + 1
    z0 = max(int(round(height * (1 - fraction))), 1)
    box = np.zeros(occ.shape, dtype=bool)
    box[:, :, z0:] = True
    return box


def check(result: dict, bricks: list[Brick], box: np.ndarray) -> dict:
    locked, _, region = split_bricks(bricks, box)
    out = result['bricks']
    occupancy(out)  # raises on overlap / out of bounds
    return {
        'locked_verbatim': all(b in set(out) for b in locked) and len(locked) == sum(1 for b in out if b in set(locked)),
        'new_inside_region': all(region[b.slice].all() for b in result['new']),
        'canonical_order': out == canonical_order(out),
    }


def main(data_dir: str, out_dir: str, n: int = 4, synset: str = '03001627'):
    os.makedirs(out_dir, exist_ok=True)
    seen, structures = set(), []
    for s in load_structures(data_dir, 'test'):
        if s.category_id == synset and s.object_id not in seen and 60 <= len(s.bricks) <= 200:
            seen.add(s.object_id)
            structures.append(s)
        if len(structures) >= n + 1:
            break
    editor = BrickFillGPT(use_gurobi=False, device='cuda')  # connectivity-only check until a Gurobi licence exists
    donor = structures[-1]
    rows = []
    for s in structures[:n]:
        box = top_box(s.bricks)
        locked, inside, region = split_bricks(s.bricks, box)
        occ_inside = occupancy(inside) & region if inside else np.zeros_like(region)
        for tag, caption in (('same_caption', s.captions[0]), ('swapped_caption', donor.captions[0])):
            t0 = time.perf_counter()
            res = editor.edit(caption, s.bricks, box, seed=0)
            dt = time.perf_counter() - t0
            new_occ = occupancy(res['new']) if res['new'] else np.zeros_like(region)
            iou = float((new_occ & occ_inside).sum() / max((new_occ | occ_inside).sum(), 1))
            row = {'structure': s.structure_id[:8], 'mode': tag, 'caption': caption[:70], 'n_locked': len(locked),
                   'n_original_region': len(inside), 'n_new': len(res['new']), 'region_iou': round(iou, 3),
                   'stable(connectivity)': res['stable'], 'regenerations': res['n_regenerations'], 'seconds': round(dt, 1),
                   **check(res, s.bricks, box)}
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
            with open(os.path.join(out_dir, f'{s.structure_id[:8]}_{tag}.txt'), 'w') as f:
                f.write(bricks_to_txt(res['bricks']))
        with open(os.path.join(out_dir, f'{s.structure_id[:8]}_original.txt'), 'w') as f:
            f.write(bricks_to_txt(s.bricks))
        np.save(os.path.join(out_dir, f'{s.structure_id[:8]}_box.npy'), box)
    with open(os.path.join(out_dir, 'v0_smoke.json'), 'w') as f:
        json.dump(rows, f, indent=1)
    ok = all(r['locked_verbatim'] and r['new_inside_region'] and r['canonical_order'] for r in rows)
    print('ALL INVARIANTS HOLD' if ok else 'INVARIANT VIOLATION', f'({len(rows)} edits)')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 4, sys.argv[4] if len(sys.argv) > 4 else '03001627')
