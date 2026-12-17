"""Look at within-layer brick order and horizontal placement in StableText2Brick. Usage: python -I d1b_layer_order.py <dataset_dir>"""
import glob, re, sys
from collections import Counter, defaultdict
import numpy as np
import pyarrow.parquet as pq

BRICK_RE = re.compile(r'(\d+)x(\d+) \((\d+),(\d+),(\d+)\)')
parse = lambda t: [tuple(map(int, m)) for m in BRICK_RE.findall(t)]  # (h,w,x,y,z)

files = sorted(glob.glob(f'{sys.argv[1]}/data/test-*.parquet'))
df = pq.read_table(files[0], columns=['structure_id', 'category_id', 'bricks']).to_pandas()
structs = [parse(t) for t in df['bricks']]

print("== one structure, first 24 bricks (h,w,x,y,z):")
for b in structs[3][:24]:
    print(b, end=' ')
print("\n")

# candidate within-layer keys
cands = {
    'x,y': lambda b: (b[2], b[3]), 'y,x': lambda b: (b[3], b[2]),
    '-x,y': lambda b: (-b[2], b[3]), 'x,-y': lambda b: (b[2], -b[3]),
    '-x,-y': lambda b: (-b[2], -b[3]), 'y,-x': lambda b: (b[3], -b[2]),
    '-y,x': lambda b: (-b[3], b[2]), '-y,-x': lambda b: (-b[3], -b[2]),
    'cx,cy': lambda b: (b[2] + b[0] / 2, b[3] + b[1] / 2), 'cy,cx': lambda b: (b[3] + b[1] / 2, b[2] + b[0] / 2),
    'area,x,y': lambda b: (b[0] * b[1], b[2], b[3]), '-area,x,y': lambda b: (-b[0] * b[1], b[2], b[3]),
}
score = {k: 0 for k in cands}; n_layers = 0
for bricks in structs:
    layers = defaultdict(list)
    for b in bricks:
        layers[b[4]].append(b)
    for z, lb in layers.items():
        if len(lb) < 4:
            continue
        n_layers += 1
        for k, fn in cands.items():
            ks = [fn(b) for b in lb]
            score[k] += all(ks[i] <= ks[i + 1] for i in range(len(ks) - 1))
print("fraction of layers (>=4 bricks) monotone under each key:")
for k, v in sorted(score.items(), key=lambda kv: -kv[1]):
    print(f"  {k:10s} {v / n_layers:.3f}")

# is each brick adjacent (touching) the previous one within a layer? (a build-order signature)
touch = tot = 0
for bricks in structs[:800]:
    for a, b in zip(bricks, bricks[1:]):
        if a[4] != b[4]:
            continue
        tot += 1
        ax0, ax1, ay0, ay1 = a[2], a[2] + a[0], a[3], a[3] + a[1]
        bx0, bx1, by0, by1 = b[2], b[2] + b[0], b[3], b[3] + b[1]
        dx = max(ax0 - bx1, bx0 - ax1, 0); dy = max(ay0 - by1, by0 - ay1, 0)
        touch += (dx + dy) == 0 or (dx == 0 and dy == 0)
print(f"\nconsecutive same-layer bricks touching edge-to-edge: {touch / tot:.3f} (n={tot})")

# horizontal placement: is the object centred? max extent distribution
ext, off = [], []
for bricks in structs:
    xs0 = min(b[2] for b in bricks); xs1 = max(b[2] + b[0] for b in bricks)
    ys0 = min(b[3] for b in bricks); ys1 = max(b[3] + b[1] for b in bricks)
    ext.append(max(xs1 - xs0, ys1 - ys0)); off.append((xs0, 20 - xs1, ys0, 20 - ys1))
print("\nmax horizontal extent histogram:", sorted(Counter(ext).items()))
off = np.array(off)
print("margins (x_lo, x_hi, y_lo, y_hi) mean:", off.mean(axis=0).round(2), " min:", off.min(axis=0))
zmax = [max(b[4] for b in bricks) + 1 for bricks in structs]
print("height (layers) histogram:", sorted(Counter(zmax).items()))
