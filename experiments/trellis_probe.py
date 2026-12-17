"""Detail-layer probe, step 2 (trellis env): TRELLIS stage 2 on a brick-derived sparse structure vs free text-to-3D.

Usage: python -I trellis_probe.py <trellis_repo_dir> <prep_dir> <out_dir> [prompt_suffix]
For every folder in <prep_dir> (from trellis_prep.py) writes <out_dir>/<name>/{conditioned.npz, free.npz} with mesh vertices/faces.
Geometry only: no Gaussian rendering / texture baking (those need extra CUDA extensions).
"""
import json
import os
import sys
import time

os.environ.setdefault('ATTN_BACKEND', 'sdpa')  # PyTorch scaled-dot-product attention: no flash-attn / xformers build
os.environ.setdefault('SPCONV_ALGO', 'native')

import numpy as np
import torch


def main(repo: str, prep_dir: str, out_dir: str, suffix: str = ''):
    sys.path.insert(0, repo)
    # open3d / utils3d / rembg are imported by TRELLIS at module level but never called on this path: use import stubs
    shims = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'trellis_shims')
    sys.path.append(shims)  # also holds a pure-PyTorch `flash_attn` (no sm_120 kernels exist for the real one)
    import flexicubes_stub
    flexicubes_stub.install()  # the FlexiCubes submodule is not fetched: marching cubes on the decoder SDF instead
    from trellis.pipelines import TrellisTextTo3DPipeline
    pipeline = TrellisTextTo3DPipeline.from_pretrained('microsoft/TRELLIS-text-xlarge')
    pipeline.cuda()
    for name in sorted(os.listdir(prep_dir)):
        folder = os.path.join(prep_dir, name)
        if not os.path.exists(os.path.join(folder, 'coords.npy')):
            continue
        meta = json.load(open(os.path.join(folder, 'meta.json')))
        prompt = (meta['caption'] + ' ' + suffix).strip()
        coords = torch.from_numpy(np.load(os.path.join(folder, 'coords.npy'))).int()
        coords = torch.cat([torch.zeros(len(coords), 1, dtype=torch.int32), coords], dim=1).cuda()  # [batch, x, y, z]
        os.makedirs(os.path.join(out_dir, name), exist_ok=True)

        torch.manual_seed(1)
        t0 = time.perf_counter()
        cond = pipeline.get_cond([prompt])
        slat = pipeline.sample_slat(cond, coords, {})
        mesh = pipeline.decode_slat(slat, ['mesh'])['mesh'][0]
        np.savez(os.path.join(out_dir, name, 'conditioned.npz'), vertices=mesh.vertices.cpu().numpy(), faces=mesh.faces.cpu().numpy())
        print(f'{name}: skeleton-conditioned mesh {len(mesh.faces)} faces in {time.perf_counter() - t0:.1f}s | {prompt[:70]}', flush=True)

        t0 = time.perf_counter()
        free = pipeline.run(prompt, seed=1, formats=['mesh'])['mesh'][0]
        np.savez(os.path.join(out_dir, name, 'free.npz'), vertices=free.vertices.cpu().numpy(), faces=free.faces.cpu().numpy())
        print(f'{name}: free text-to-3D mesh {len(free.faces)} faces in {time.perf_counter() - t0:.1f}s', flush=True)
    print('PROBE_DONE')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else '')
