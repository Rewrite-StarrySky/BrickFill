"""Our side of the E3b collider comparison (pilot): box colliders of the brick-derived asset for the same objects as the TRELLIS probe.
Usage (skin env): python -I colliders_ours.py <data_dir> <prep_dir> <out_json>"""
import json
import os
import sys
import time

from brickskin.bricks import canonical_order
from brickskin.data import load_structures
from brickskin.physics import build_asset, merge_colliders


def main(data_dir, prep_dir, out_json):
    wanted = {}
    for name in sorted(os.listdir(prep_dir)):
        meta = os.path.join(prep_dir, name, 'meta.json')
        if os.path.exists(meta):
            wanted[json.load(open(meta))['structure_id']] = name
    rows = []
    for s in load_structures(data_dir, 'test'):
        if s.structure_id in wanted:
            bricks = canonical_order(s.bricks)
            t0 = time.perf_counter()
            asset = build_asset(bricks)
            rows.append({'name': wanted[s.structure_id], 'bricks': len(bricks), 'parts': len(asset.parts), 'colliders': asset.n_colliders,
                         'collider_seconds': asset.timings['colliders'], 'build_seconds': time.perf_counter() - t0,
                         'stable': asset.stability['stable'], 'stability_method': asset.stability['method'],
                         'watertight_parts': all(m.is_watertight for m in asset.parts.values())})
            print(rows[-1], flush=True)
    with open(out_json, 'w') as f:
        json.dump(sorted(rows, key=lambda r: r['name']), f, indent=1)


if __name__ == '__main__':
    main(*sys.argv[1:4])
