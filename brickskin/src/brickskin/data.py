"""Loading StableText2Brick (HF `AvaLovelace/StableText2Brick`, stored as parquet shards)."""
from __future__ import annotations

import glob
from dataclasses import dataclass

import numpy as np
import pyarrow.parquet as pq

from .bricks import Brick, parse_bricks


@dataclass
class Structure:
    structure_id: str
    object_id: str  # ShapeNet model id
    category_id: str  # ShapeNet synset id
    captions: list[str]
    bricks: list[Brick]


def load_structures(data_dir: str, split: str = 'test', limit: int | None = None) -> list[Structure]:
    """Reads `<data_dir>/data/<split>-*.parquet`; `split` is 'train' or 'test'."""
    files = sorted(glob.glob(f'{data_dir}/data/{split}-*.parquet'))
    if not files:
        raise FileNotFoundError(f'No {split} shards under {data_dir}/data')
    out: list[Structure] = []
    for path in files:
        table = pq.read_table(path, columns=['structure_id', 'object_id', 'category_id', 'captions', 'bricks'])
        for row in table.to_pylist():
            out.append(Structure(row['structure_id'], row['object_id'], row['category_id'],
                                 list(row['captions']), parse_bricks(row['bricks'])))
            if limit is not None and len(out) >= limit:
                return out
    return out


def dataset_scores_to_code_scores(scores: np.ndarray) -> np.ndarray:
    """Dataset `stability_scores` are paper-style (1 = safest, 0 = unstable, empty voxels = 1).

    Upstream code (`BrickStructure.stability_scores`) uses 1 - dataset score: 0 for empty voxels, 1 = unstable.
    """
    return 1.0 - scores
