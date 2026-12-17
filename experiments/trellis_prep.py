"""Detail-layer probe, step 1 (skin env): turn brick skeletons into TRELLIS sparse structures.

TRELLIS stage 2 expects the active voxels of a 64^3 grid over [-0.5, 0.5]^3 that the object SURFACE passes through. We take our
smooth skin (z-up, z scaled by 1.2), normalise it into the cube and voxelise its surface at 64^3.

Usage: python -I trellis_prep.py <dataset_dir> <out_dir>
Writes <out_dir>/<name>/{coords.npy (N x 3 int), skin_unit.ply, meta.json}.
"""
import json
import os
import sys

import numpy as np

from brickskin.bricks import Z_SCALE, occupancy
from brickskin.data import load_structures
from brickskin.smooth import SkinConfig, smooth_skin

RES = 64
WANTED = [('04256520', 'sofa', 110), ('03001627', 'armchair', 150), ('04379243', 'round_table', 120), ('02958343', 'car', 120)]


def pick(data_dir):
    chosen, seen = {}, set()
    for s in load_structures(data_dir, 'test'):
        for synset, name, min_bricks in WANTED:
            if s.category_id == synset and synset not in chosen and s.object_id not in seen and len(s.bricks) >= min_bricks:
                seen.add(s.object_id)
                chosen[synset] = (name, s)
    return [chosen[w[0]] for w in WANTED]


def main(data_dir: str, out_dir: str):
    for name, s in pick(data_dir):
        occ = occupancy(s.bricks)
        mesh = smooth_skin(occ, SkinConfig(tube=0.3)).mesh.copy()
        mesh.vertices = mesh.vertices * np.array([1.0, 1.0, Z_SCALE])  # physical aspect of a brick
        centre = (mesh.bounds[0] + mesh.bounds[1]) / 2
        scale = 0.95 / float(np.max(mesh.bounds[1] - mesh.bounds[0]))
        mesh.vertices = (mesh.vertices - centre) * scale  # fits [-0.475, 0.475]^3, as TRELLIS-normalised objects do
        voxels = mesh.voxelized(pitch=1.0 / RES)
        idx = np.floor((np.asarray(voxels.points) + 0.5) * RES).astype(int)
        idx = np.unique(np.clip(idx, 0, RES - 1), axis=0)
        folder = os.path.join(out_dir, name)
        os.makedirs(folder, exist_ok=True)
        np.save(os.path.join(folder, 'coords.npy'), idx.astype(np.int32))
        mesh.export(os.path.join(folder, 'skin_unit.ply'))
        meta = {'name': name, 'structure_id': s.structure_id, 'caption': s.captions[0], 'n_active_voxels': int(len(idx)),
                'centre_index_space': centre.tolist(), 'scale': scale, 'z_scale': Z_SCALE}
        json.dump(meta, open(os.path.join(folder, 'meta.json'), 'w'), indent=1)
        print(f'{name}: {len(idx)} active voxels at {RES}^3 | caption: {s.captions[0][:70]}')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
