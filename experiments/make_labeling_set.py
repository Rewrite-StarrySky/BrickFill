"""Builds the part-labelling set and the self-contained labelling page for the teammates (E2).

Usage (skin env): python -I make_labeling_set.py <dataset_dir> <template_html> <out_html> <out_json>
                  [--per_category 5] [--extra_furniture 3] [--annotators 3] [--seed 0]
Unique test objects with >= 30 bricks, stratified by category (every category appears; furniture gets extras). The first structure of
each category is a shared item that every annotator labels (inter-annotator agreement); the rest are dealt round-robin to the annotators.
The page embeds the data, needs no server and no internet, and stores progress in the browser.
"""
import argparse
import json
import time
from collections import defaultdict

import numpy as np

from brickskin.data import load_structures

CATEGORIES = {'02801938': '籃子 basket', '02818832': '床 bed', '02828884': '長椅 bench', '02843684': '鳥屋 birdhouse',
              '02871439': '書架 bookshelf', '02876657': '瓶子 bottle', '02880940': '碗 bowl', '02924116': '巴士 bus',
              '02942699': '相機 camera', '02958343': '汽車 car', '03001627': '椅子 chair', '03467517': '吉他 guitar',
              '03593526': '罐子 jar', '03797390': '馬克杯 mug', '03928116': '鋼琴 piano', '03991062': '花盆 pot',
              '04256520': '沙發 sofa', '04379243': '桌子 table', '04460130': '塔 tower', '04468005': '火車 train',
              '04530566': '船 watercraft'}
FURNITURE = ['03001627', '04379243', '04256520', '02818832', '02828884', '02871439']


def main():
    p = argparse.ArgumentParser()
    p.add_argument('data_dir')
    p.add_argument('template')
    p.add_argument('out_html')
    p.add_argument('out_json')
    p.add_argument('--per_category', type=int, default=5)
    p.add_argument('--extra_furniture', type=int, default=3)
    p.add_argument('--annotators', type=int, default=3)
    p.add_argument('--seed', type=int, default=0)
    a = p.parse_args()
    rng = np.random.default_rng(a.seed)
    by_cat, seen = defaultdict(list), set()
    for s in load_structures(a.data_dir, 'test'):
        if s.object_id not in seen and len(s.bricks) >= 30:
            seen.add(s.object_id)
            by_cat[s.category_id].append(s)
    structures = []
    for cat in sorted(by_cat):
        pool = by_cat[cat]
        take = min(len(pool), a.per_category + (a.extra_furniture if cat in FURNITURE else 0))
        for k, i in enumerate(rng.permutation(len(pool))[:take]):
            s = pool[int(i)]
            structures.append({'id': s.structure_id, 'object_id': s.object_id, 'category': cat, 'category_name': CATEGORIES.get(cat, cat),
                               'caption': s.captions[0], 'group': 'shared' if k == 0 else -1,
                               'bricks': [[b.h, b.w, b.x, b.y, b.z] for b in s.bricks]})
    rest = [s for s in structures if s['group'] == -1]
    for j, i in enumerate(rng.permutation(len(rest))):
        rest[int(i)]['group'] = j % a.annotators
    meta = {'dataset': 'StableText2Brick, test split, unique objects with >= 30 bricks', 'seed': a.seed, 'n_structures': len(structures),
            'n_shared': sum(s['group'] == 'shared' for s in structures), 'annotators': a.annotators,
            'created': time.strftime('%Y-%m-%d')}
    data = {'meta': meta, 'structures': structures}
    with open(a.out_json, 'w') as f:
        json.dump(data, f, ensure_ascii=False)
    html = open(a.template, encoding='utf-8').read()
    assert '/*__DATA__*/null' in html
    with open(a.out_html, 'w', encoding='utf-8') as f:
        f.write(html.replace('/*__DATA__*/null', json.dumps(data, ensure_ascii=False, separators=(',', ':'))))
    per_annotator = [sum(s['group'] in ('shared', g) for s in structures) for g in range(a.annotators)]
    print(f'{len(structures)} structures ({meta["n_shared"]} shared); per annotator {per_annotator}; page {len(html) // 1024} KB template')


if __name__ == '__main__':
    main()
