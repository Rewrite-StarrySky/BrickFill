# BrickFill

Born-editable, physically stable brick assets via part decomposition and interface-compatible part variants.
NYCU Generative AI (IIAI30018) final project, built on [BrickGPT](https://github.com/AvaLovelace1/BrickGPT).

- `brickskin/` — Python package: smooth skin, part decomposition, GLB export with sockets, physics recompute
- `experiments/` — data audit, BrickFill V0/V1 (FIM-LoRA) training and evaluation, figures
- `report/` — paper draft and claims ledger

## Current results (work in progress)

### Bricks → smooth skin → semantic parts
Left to right: BrickGPT brick structure, default smooth skin, rounder skin, automatically carved parts.

![Bricks to smooth skin and parts](docs/images/smooth_gallery2.png)

### Part decomposition (fine vs. coarse)
Each colour is a separate, editable part (e.g. chair back, seat, legs).

<img src="docs/images/parts_fine_vs_coarse.png" width="420">

### BrickFill: regional infilling (experiment E4)
Green = region removed from the original; orange = what each method fills back in, with the rest kept brick-for-brick.
Columns: original, V0 (training-free forced decoding), V0 decoding with the fine-tuned model, V1 (FIM-LoRA), retrieval baseline.
Results are mixed and still being evaluated.

![BrickFill infilling examples](docs/images/e4_examples.png)

### Low-poly output style
Default skin decimated to 3000 / 1000 / 400 faces with flat shading.

![Low-poly gallery](docs/images/lowpoly_gallery.png)

Not included (rebuild locally): `BrickGPT/` (clone upstream), `data/StableText2Brick/` (`experiments/fetch_dataset.py`), `.venvs/`, `out/`.
