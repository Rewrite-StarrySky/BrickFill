"""E3 / E3b baseline (pilot): meshes from direct 3D generation (TRELLIS free text-to-3D) as an artist would receive them.
For every <probe_dir>/<name>/free.npz: mesh health (components, watertight, winding, volume) and CoACD convex decomposition
(hull count, seconds) on a decimated copy. Our side of the comparison is `colliders_ours.py`.

Usage (coacd env): python -I baseline_direct_mesh.py <probe_dir> <out_json> [--faces 20000] [--threshold 0.05]
"""
import argparse
import json
import os
import time

import coacd
import numpy as np
import trimesh


def main():
    p = argparse.ArgumentParser()
    p.add_argument('probe_dir')
    p.add_argument('out_json')
    p.add_argument('--faces', type=int, default=20000)
    p.add_argument('--threshold', type=float, default=0.05)
    a = p.parse_args()
    rows = []
    for name in sorted(os.listdir(a.probe_dir)):
        path = os.path.join(a.probe_dir, name, 'free.npz')
        if not os.path.exists(path):
            continue
        d = np.load(path)
        mesh = trimesh.Trimesh(d['vertices'], d['faces'], process=False)
        parts = mesh.split(only_watertight=False)
        row = {'name': name, 'faces': int(len(mesh.faces)), 'vertices': int(len(mesh.vertices)), 'components': int(len(parts)),
               'watertight': bool(mesh.is_watertight), 'winding_consistent': bool(mesh.is_winding_consistent),
               'volume': float(mesh.volume) if mesh.is_watertight else None,
               'inward_shells': int(sum(1 for q in parts if q.is_watertight and q.volume < 0))}
        small = mesh.simplify_quadric_decimation(face_count=a.faces) if len(mesh.faces) > a.faces else mesh
        t0 = time.perf_counter()
        hulls = coacd.run_coacd(coacd.Mesh(small.vertices, small.faces), threshold=a.threshold)
        row.update({'coacd_input_faces': int(len(small.faces)), 'coacd_hulls': len(hulls), 'coacd_seconds': time.perf_counter() - t0,
                    'coacd_threshold': a.threshold})
        rows.append(row)
        print(f'{name}: {row["faces"]} faces, {row["components"]} components, watertight {row["watertight"]}, inward shells {row["inward_shells"]}; '
              f'CoACD({row["coacd_input_faces"]} faces) -> {row["coacd_hulls"]} hulls in {row["coacd_seconds"]:.1f}s', flush=True)
    with open(a.out_json, 'w') as f:
        json.dump(rows, f, indent=1)


if __name__ == '__main__':
    main()
