"""Build the BrickFill V1 fine-tuning set: fill-in-the-middle examples (+ original text->structure examples) as chat `messages`.

Usage: python -I build_fim_dataset.py <dataset_dir> <out_dir> [n_train=20000] [original_fraction=0.3] [n_eval=1000] [workers=16]
Writes <out_dir>/train.jsonl (from the dataset's train split) and eval.jsonl (from its test split; the splits share no object).
Each line is {"messages": [system, user, assistant]} -- the format `trl sft` and upstream `prepare_finetuning_dataset.py` use.
Parallel: every worker builds its own share with its own random stream; progress is printed as chunks finish.
"""
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from brickskin.data import load_structures
from brickskin.fill.data import make_fim_example, original_example

_STRUCTURES = None


def _init(data_dir: str, split: str):
    global _STRUCTURES
    _STRUCTURES = load_structures(data_dir, split)


def _build_chunk(args):
    n, original_fraction, seed, with_map = args
    rng = np.random.default_rng(seed)
    rows, modes = [], Counter()
    while len(rows) < n:
        s = _STRUCTURES[int(rng.integers(len(_STRUCTURES)))]
        caption = s.captions[int(rng.integers(len(s.captions)))]
        ex = (original_example(s.bricks, caption) if rng.random() < original_fraction
              else make_fim_example(s.bricks, caption, rng, with_map=with_map))
        if ex is None:
            continue
        rows.append({'messages': ex['messages']})
        modes[ex['mode']] += 1
    return rows, modes


def build(data_dir: str, split: str, n: int, original_fraction: float, workers: int, seed0: int, with_map: bool = False):
    chunk = max(n // (workers * 4), 50)
    jobs = [(min(chunk, n - i * chunk), original_fraction, seed0 + i, with_map) for i in range((n + chunk - 1) // chunk)]
    rows, modes, t0 = [], Counter(), time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=(data_dir, split)) as pool:
        futures = [pool.submit(_build_chunk, j) for j in jobs]
        for k, f in enumerate(as_completed(futures), start=1):
            r, m = f.result()
            rows.extend(r)
            modes.update(m)
            print(f'  [{split}] {len(rows)}/{n} examples ({time.perf_counter() - t0:.0f}s)', flush=True)
    return rows, modes


def main(data_dir: str, out_dir: str, n_train: int = 20000, original_fraction: float = 0.3, n_eval: int = 1000, workers: int = 16,
         with_map: bool = False, seed0: int = 0):
    os.makedirs(out_dir, exist_ok=True)
    for split, n, name, base in (('train', n_train, 'train', 1000), ('test', n_eval, 'eval', 9000)):
        rows, modes = build(data_dir, split, n, original_fraction, workers, base + seed0, with_map)
        path = os.path.join(out_dir, f'{name}.jsonl')
        with open(path, 'w') as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
        chars = np.array([sum(len(m['content']) for m in r['messages']) for r in rows])
        print(f'{name}: {len(rows)} examples; modes {dict(modes)}; characters per example median {int(np.median(chars))}, '
              f'max {int(chars.max())} -> {path}', flush=True)


if __name__ == '__main__':
    argv = [x for x in sys.argv[1:] if not x.startswith('--')]
    flags = [x for x in sys.argv[1:] if x.startswith('--')]
    seed0 = int(sys.argv[sys.argv.index('--seed0') + 1]) if '--seed0' in sys.argv else 0
    if '--seed0' in sys.argv:
        argv.remove(str(seed0))
    main(argv[0], argv[1], int(argv[2]) if len(argv) > 2 else 20000, float(argv[3]) if len(argv) > 3 else 0.3,
         int(argv[4]) if len(argv) > 4 else 1000, int(argv[5]) if len(argv) > 5 else 16, with_map='--map' in flags, seed0=seed0)
