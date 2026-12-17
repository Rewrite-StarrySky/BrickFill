"""Figure for E4: the original structure and what each method put into the region (skin env, CPU).

Usage (skin env): python -I e4_figure.py <dataset_dir> <trials_dir> <out_png> [--per_mode 2] [--seed 0]
`trials_dir` holds <method>/trials.jsonl files (e.g. out/e4/run2). Rows are the FIRST structures of the seeded case order, per region mode,
that every shown method has finished: nothing is selected by quality. Gray = locked bricks (identical in every method),
green = the original bricks of the region, orange = the bricks a method generated for it.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import trimesh

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e4_fill_eval as e4  # noqa: E402
from brickskin.bricks import canonical_order, occupancy, parse_bricks  # noqa: E402
from brickskin.render import Cell, render_rows  # noqa: E402

LOCKED, ORIGINAL, NEW = (0.70, 0.72, 0.76), (0.42, 0.74, 0.45), (0.96, 0.58, 0.18)
COLUMNS = [('original', 'Original region'), ('v0', 'V0 (released, training-free)'), ('v0ft', 'V0 decoding, fine-tuned'),
           ('v1', 'V1 (FIM prompt)'), ('retrieve', 'Retrieval (kit-bash)')]


def voxel_mesh(layers: list[tuple[np.ndarray, tuple]]) -> tuple[trimesh.Trimesh, np.ndarray]:
    """One quad (two triangles, outward winding) per exposed voxel face; `layers` = [(bool occupancy, rgb), ...], later layers win."""
    union = np.zeros_like(layers[0][0])
    colour = np.zeros(union.shape + (3,))
    for occ, rgb in layers:
        union |= occ
        colour[occ] = rgb
    padded = np.pad(union, 1)
    verts, faces, face_colours = [], [], []
    for axis in range(3):
        u, v = (axis + 1) % 3, (axis + 2) % 3
        for sign in (1, -1):
            step = np.zeros(3, dtype=int)
            step[axis] = sign
            for x, y, z in np.argwhere(union):
                nx, ny, nz = np.array([x, y, z]) + step + 1
                if padded[nx, ny, nz]:
                    continue
                base = np.array([x, y, z], dtype=float)
                if sign > 0:
                    base[axis] += 1
                eu, ev = np.zeros(3), np.zeros(3)
                eu[u], ev[v] = 1.0, 1.0
                if sign < 0:
                    eu, ev = ev, eu
                i = len(verts)
                verts.extend([base, base + eu, base + eu + ev, base + ev])
                faces.extend([[i, i + 1, i + 2], [i, i + 2, i + 3]])
                face_colours.extend([colour[x, y, z]] * 2)
    return trimesh.Trimesh(np.array(verts), np.array(faces), process=False), np.array(face_colours)


def load_trials(trials_dir: str) -> dict:
    out = {}
    for path in glob.glob(os.path.join(trials_dir, '*', 'trials.jsonl')):
        for line in open(path):
            r = json.loads(line)
            out[(r['method'], r['structure_id'], r['mode'], r['seed'])] = r
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('data_dir')
    p.add_argument('trials_dir')
    p.add_argument('out_png')
    p.add_argument('--per_mode', type=int, default=2)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--methods', nargs='+', default=['v0', 'v0ft', 'v1', 'retrieve'])
    a = p.parse_args()
    trials = load_trials(a.trials_dir)
    cases = e4.pick_cases(a.data_dir, 40, ['box', 'part', 'suffix'])
    rows, chosen, used = [], [], {'box': 0, 'part': 0, 'suffix': 0}
    for case in cases:
        if used[case['mode']] >= a.per_mode:
            continue
        key = lambda m: (m, case['structure_id'], case['mode'], 0 if m == 'retrieve' else a.seed)
        if not all(key(m) in trials for m in a.methods):
            continue
        used[case['mode']] += 1
        chosen.append(case)
        locked_occ = occupancy(case['locked'])
        row = []
        for col, title in COLUMNS:
            if col != 'original' and col not in a.methods:
                continue
            if col == 'original':
                region_bricks, text = case['inside'], title + f' ({len(case["inside"])} bricks)'
            else:
                t = trials[key(col)]
                region_bricks = parse_bricks(t['new_text'])
                text = f'{title.split(" (")[0]}: IoU {t["region_iou"]:.2f}, {t["n_region_bricks"]} bricks' + ('' if t['connected'] else ', NOT connected')
            region_occ = occupancy(region_bricks) if region_bricks else np.zeros_like(locked_occ)
            mesh, colours = voxel_mesh([(locked_occ, LOCKED), (region_occ, ORIGINAL if col == 'original' else NEW)])
            row.append(Cell(f'{case["mode"]} | {text}', mesh, smooth=False, face_colors=colours))
        rows.append(row)
    if not rows:
        raise SystemExit('no case has finished for every method yet')
    render_rows(rows, a.out_png, size=330)
    print(f'{len(rows)} rows ({", ".join(f"{k}: {v}" for k, v in used.items())}) -> {a.out_png}')
    for c in chosen:
        print(f'  {c["mode"]:6s} {c["structure_id"][:8]} "{c["caption"][:70]}"')


if __name__ == '__main__':
    main()
