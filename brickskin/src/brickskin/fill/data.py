"""BrickFill V1 training data: fill-in-the-middle examples built automatically from StableText2Brick structures.

A random region of a structure is masked. The prompt contains the locked bricks (canonical order), the region box and the
caption; the answer is the region's bricks in canonical order. Concatenating prompt bricks and answer bricks gives back the
original structure, so no new labels are needed.
"""
from __future__ import annotations

import numpy as np

from ..bricks import Brick, DIM, bricks_to_txt, canonical_order, occupancy
from ..parts import box_decomposition, part_infos
from .region import split_bricks

SYSTEM = 'You are a helpful assistant.'
_HEADER = ('Create a LEGO model of the input by filling in the region marked below. Format your response as a list of '
           'bricks: <brick dimensions> <brick position>, where the brick position is (x,y,z).\n'
           'Allowed brick dimensions are 2x4, 4x2, 2x6, 6x2, 1x2, 2x1, 1x4, 4x1, 1x6, 6x1, 1x8, 8x1, 1x1, 2x2.\n'
           'All bricks are 1 unit tall.\n\n')


def original_instruction(caption: str) -> str:
    """Verbatim copy of upstream `brickgpt.models.create_instruction` (kept torch-free; a test compares them)."""
    return ('Create a LEGO model of the input. Format your response as a list of bricks: '
            '<brick dimensions> <brick position>, where the brick position is (x,y,z).\n'
            'Allowed brick dimensions are 2x4, 4x2, 2x6, 6x2, 1x2, 2x1, 1x4, 4x1, 1x6, 6x1, 1x8, 8x1, 1x1, 2x2.\n'
            'All bricks are 1 unit tall.\n\n'
            '### Input:\n'
            f'{caption}')


def original_example(bricks: list[Brick], caption: str) -> dict:
    """Plain text-to-structure example in the original BrickGPT training format (mixed into the FIM data)."""
    return {'messages': [{'role': 'system', 'content': SYSTEM},
                         {'role': 'user', 'content': original_instruction(caption)},
                         {'role': 'assistant', 'content': bricks_to_txt(canonical_order(bricks))}],
            'mode': 'original', 'n_locked': 0, 'n_target': len(bricks)}


def region_map(locked: list[Brick], lo: tuple[int, int, int], hi: tuple[int, int, int], max_cells: int = 1500) -> str:
    """Layer-by-layer picture of the region box: `#` = voxel taken by a locked brick, `.` = free. Rows run over x from hi-1 down to lo and
    columns over y from hi-1 down to lo, the canonical generation order (x and y descending), so the first free cell in reading order
    is where the next brick of the answer starts. Boxes with more than `max_cells` voxels are not drawn."""
    cells = (hi[0] - lo[0]) * (hi[1] - lo[1]) * (hi[2] - lo[2])
    if cells > max_cells:
        return f'(map omitted: the region has {cells} voxels)\n'
    occ = occupancy(locked) if locked else np.zeros((DIM, DIM, DIM), dtype=bool)
    lines = []
    for z in range(lo[2], hi[2]):
        lines.append(f'z={z}')
        for x in range(hi[0] - 1, lo[0] - 1, -1):
            lines.append(f'x={x:<2d} ' + ''.join('#' if occ[x, y, z] else '.' for y in range(hi[1] - 1, lo[1] - 1, -1)))
    return '\n'.join(lines) + '\n'


def fill_instruction(caption: str, locked: list[Brick], lo: tuple[int, int, int], hi: tuple[int, int, int],
                     with_map: bool = False) -> str:
    region = f'### Region to fill: x in [{lo[0]}, {hi[0]}), y in [{lo[1]}, {hi[1]}), z in [{lo[2]}, {hi[2]})\n'
    drawing = ''
    if with_map:
        drawing = (f"### Region map (rows: x from {hi[0] - 1} down to {lo[0]}; columns: y from {hi[1] - 1} down to {lo[1]}; "
                   f"'#' = taken by an existing brick, '.' = free):\n{region_map(locked, lo, hi)}")
    return f'{_HEADER}### Existing bricks (do not change):\n{bricks_to_txt(locked)}{region}{drawing}### Input:\n{caption}'


def random_box(bricks: list[Brick], rng: np.random.Generator, mode: str) -> tuple[tuple, tuple]:
    """Box corners (lo inclusive, hi exclusive). `box`: random block around a random brick; `suffix`: everything from
    a layer upwards; `part`: bounding box of one part of the box decomposition."""
    occ = occupancy(bricks)
    idx = np.argwhere(occ)
    top = int(idx[:, 2].max()) + 1
    if mode == 'suffix':
        z0 = int(rng.integers(max(top // 3, 1), max(top, 2)))
        return (0, 0, z0), (DIM, DIM, DIM)
    if mode == 'part':
        infos = [p for p in part_infos(box_decomposition(occ)) if p.volume >= 6]
        if infos:
            p = infos[int(rng.integers(len(infos)))]
            return p.lo, p.hi
    centre = idx[rng.integers(len(idx))]
    half = np.array([rng.integers(2, 8), rng.integers(2, 8), rng.integers(1, 6)])
    lo = np.maximum(centre - half, 0)
    hi = np.minimum(centre + half + 1, DIM)
    return tuple(int(v) for v in lo), tuple(int(v) for v in hi)


def make_fim_example(bricks: list[Brick], caption: str, rng: np.random.Generator, mode: str | None = None,
                     max_tries: int = 20, with_map: bool = False) -> dict | None:
    """One chat-format training example (`messages`) plus bookkeeping, or None if no usable region was found."""
    bricks = canonical_order(bricks)
    mode = mode or str(rng.choice(['box', 'suffix', 'part'], p=[0.5, 0.2, 0.3]))
    for _ in range(max_tries):
        lo, hi = random_box(bricks, rng, mode)
        box = np.zeros((DIM, DIM, DIM), dtype=bool)
        box[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = True
        locked, inside, _ = split_bricks(bricks, box)
        if locked and 0.05 <= len(inside) / len(bricks) <= 0.7:
            return {'messages': [{'role': 'system', 'content': SYSTEM},
                                 {'role': 'user', 'content': fill_instruction(caption, locked, lo, hi, with_map)},
                                 {'role': 'assistant', 'content': bricks_to_txt(inside)}],
                    'mode': mode, 'n_locked': len(locked), 'n_target': len(inside)}
    return None
