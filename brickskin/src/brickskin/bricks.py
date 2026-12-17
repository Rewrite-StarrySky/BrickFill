"""Lightweight brick structure utilities that do not depend on torch or Gurobi.

Conventions follow upstream BrickGPT (`brickgpt.data.brick_structure`): a brick is `h x w` studs with its
lowest-index stud at (x, y) on layer z, all bricks are 1 unit tall, and the world is a 20x20x20 grid.
Text format: one brick per line, `{h}x{w} ({x},{y},{z})`.

StableText2Brick lists bricks in the canonical order (z ascending, then x descending, then y descending);
see `experiments/d1b_layer_order.py`.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

DIM = 20
Z_SCALE = 1.2  # brick height (24 LDU) / stud pitch (20 LDU): voxels are 20 x 20 x 24 LDU
_BRICK_RE = re.compile(r'(\d+)x(\d+) \((\d+),(\d+),(\d+)\)')


@dataclass(frozen=True)
class Brick:
    h: int
    w: int
    x: int
    y: int
    z: int

    @property
    def slice(self) -> tuple[slice, slice, int]:
        return slice(self.x, self.x + self.h), slice(self.y, self.y + self.w), self.z

    @property
    def area(self) -> int:
        return self.h * self.w

    @property
    def sort_key(self) -> tuple[int, int, int]:
        """Canonical generation order of StableText2Brick: z ascending, x descending, y descending."""
        return self.z, -self.x, -self.y

    def to_txt(self) -> str:
        return f'{self.h}x{self.w} ({self.x},{self.y},{self.z})\n'

    @classmethod
    def from_txt(cls, text: str) -> Brick:
        match = _BRICK_RE.fullmatch(text.strip())
        if match is None:
            raise ValueError(f'Text format brick is ill-formatted: {text.strip()!r}')
        return cls(*map(int, match.groups()))


def parse_bricks(text: str) -> list[Brick]:
    return [Brick(*map(int, m)) for m in _BRICK_RE.findall(text)]


def bricks_to_txt(bricks: list[Brick]) -> str:
    return ''.join(b.to_txt() for b in bricks)


def canonical_order(bricks: list[Brick]) -> list[Brick]:
    return sorted(bricks, key=lambda b: b.sort_key)


def occupancy(bricks: list[Brick], dim: int = DIM) -> np.ndarray:
    """Boolean occupancy grid [x, y, z]. Raises if bricks overlap or leave the grid."""
    count = np.zeros((dim, dim, dim), dtype=np.int16)
    for b in bricks:
        if b.x < 0 or b.y < 0 or b.z < 0 or b.x + b.h > dim or b.y + b.w > dim or b.z >= dim:
            raise ValueError(f'Brick out of bounds: {b}')
        count[b.slice] += 1
    if (count > 1).any():
        raise ValueError('Bricks overlap')
    return count > 0


def brick_id_grid(bricks: list[Brick], dim: int = DIM) -> np.ndarray:
    """Grid [x, y, z] holding (index in `bricks` + 1) for occupied voxels and 0 for empty ones."""
    grid = np.zeros((dim, dim, dim), dtype=np.int32)
    for i, b in enumerate(bricks):
        grid[b.slice] = i + 1
    return grid


def grounded_bricks(bricks: list[Brick]) -> np.ndarray:
    """Per brick: connected to the ground (a brick on layer 0) through chains of stud contacts, i.e. footprints that overlap on
    adjacent layers. Same rule as upstream `connectivity_score`; True = grounded."""
    grid = brick_id_grid(bricks)
    neighbours: list[set[int]] = [set() for _ in bricks]
    for i, b in enumerate(bricks):
        if b.z + 1 < DIM:
            for j in np.unique(grid[b.x:b.x + b.h, b.y:b.y + b.w, b.z + 1]):
                if j:
                    neighbours[i].add(int(j) - 1)
                    neighbours[int(j) - 1].add(i)
    grounded = np.zeros(len(bricks), dtype=bool)
    stack = [i for i, b in enumerate(bricks) if b.z == 0]
    grounded[stack] = True
    while stack:
        for j in neighbours[stack.pop()]:
            if not grounded[j]:
                grounded[j] = True
                stack.append(j)
    return grounded
