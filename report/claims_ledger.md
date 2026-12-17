# Claims ledger

Every sentence that may end up in the paper, tagged **[AUTHORS]** (BrickGPT paper / released code), **[OURS]** (measured here, with the
script that produces it) or **[HYPOTHESIS]** (not yet tested). Numbers marked *pilot* come from a subset and must be replaced by the
full-run values before use.

## Data (StableText2Brick) — `experiments/d1_data_audit.py`, `d1b_layer_order.py`
- [OURS] 47,389 structures; train 42,604 / 25,408 unique objects; test 4,785 / 2,851 unique objects; **no object appears in both splits**.
- [OURS] 1,934 test objects have two brick layouts with identical voxels → all statistics are computed per unique object.
- [OURS] Bricks are listed in canonical order: z ascending, then x descending, then y descending (100% of layers).
- [OURS] Dataset `stability_scores` = 1 − upstream code score (1 safest, 0 unstable, empty voxels 1); all occupied voxels > 0.
- [OURS] Mean 107.6 bricks (median 92, p95 252, max 409), ~575 voxels; only ~9% interior voxels (mostly thin-walled); longest horizontal
  extent ≤ 18 (73% exactly 18); objects are anchored at x = 0 and the upper y edge.

## Skin (M1) — `brickskin/smooth.py`, `experiments/e1_skin_quality.py` (full run, 2,851 unique test objects, `out/e1/`)
- [OURS] Raw voxel-surface meshes are closed+manifold for only 79.6% of objects; all skins from our method: 100% (Wilson 95% CI [99.9, 100]).
- [OURS] Textbook Gaussian + marching cubes (level 0.5): IoU 0.598, loses 37.2% of occupied voxel centres, keeps 33% of one-voxel-thick
  voxels, and 0.5% of objects vanish entirely.
- [OURS] Practical baseline (fixed sigma 0.7, volume-matched level): IoU 0.937, 2.46% centres lost (2,551 objects lose some), thin survival 83%.
- [OURS] Strongest baseline (sigma chosen per object with the ground-truth occupancy): IoU 0.996, 183/2,851 objects (6.4%) lose centres,
  thin survival 99.8%, median 2.3 s. Our skin needs no ground truth.
- [OURS] Our skin, tube 0 and 0.15: 0/2,851 objects lose any voxel centre (IoU 1.000, thin survival 100%). Default tube 0.3: 24/2,851 (0.84%)
  lose centres, at most 1.23% of an object's voxels (median 0.18%), IoU min 0.979, mean 1.000. Tube 0.45: 97% of objects lose some, worst 15.7%.
- [OURS] Cost of the guarantee: median |volume ratio - 1| is 0.019 (tube 0) / 0.051 (tube 0.3) versus 0.014 for the oracle baseline;
  median COM drift 0.03 / 0.13 voxel versus 0.08.
- [OURS] Speed: median 0.5 s (tube 0) / 0.9 s (tube 0.3) per object versus 2.3 s for the oracle baseline (which also needs ground truth).
- [OURS] Skins are heavy: median 36,706 triangles (p95 89,501): not low-poly, LOD is required for game use.
- [OURS] Gaussian blur + clamping of the binary field is insensitive to sigma, iteration count and margin (surface stays at voxel
  mid-planes = marching cubes of the binary field); pinned planar faces made no measurable difference (identical metrics with/without).
  Smoothing strength is therefore the mesh-space `tube` bound, which is a real boxy -> rounded dial.
- [OURS] SDF heat flow with sign constraints creates cross-shaped medial-axis dents on slabs and shrinks volume — rejected.
- [OURS] Odd upsampling (x5) puts every voxel centre on the fine grid, making the centre test exact for tube 0.
- [HYPOTHESIS] Thin one-voxel features keep their serrated stair-steps by design (they are protected from smoothing).

## Parts (M2) — `brickskin/parts.py`
- [OURS] Greedy largest-box decomposition + merging gives median 3–9.5 parts per category (347 unique test objects), all parts face-connected.
- [HYPOTHESIS] Parts correspond to semantic parts (seat/back/arm/leg) — to be quantified against teammate labels (E2).

## Export (M3) — `brickskin/carve.py`, `export_gltf.py`
- [OURS] Carved parts tile the skin exactly (relative volume error ~1e-11) and are closed manifolds; GLB re-read with pygltflib and
  trimesh shows the intended hierarchy (asset root → part meshes + socket empties + one PBR material per part).
- [OURS] Skin meshes are 7k–43k triangles: not low-poly. LOD: see the section "LOD" below.
- Engine import (Godot) not yet tested: the download+run of the official Godot binary was blocked by the sandbox classifier.

## BrickFill V0 (M4) — `brickskin/fill/`, `experiments/v0_edit_smoke.py` (smoke test, 6 edits on 3 chairs: pilot only)
- [OURS] Decoding loop: at each step candidates = valid region bricks between the last emitted brick and the next locked brick, plus that
  locked brick (a trie over their token sequences is sampled with the model's own probabilities). Unit tests with stub models: locked bricks
  are emitted verbatim in canonical order, new bricks stay in the region without collisions, an oracle reconstructs the removed region exactly.
- [OURS] Real BrickGPT weights, training-free, 6/6 edits satisfy all invariants (locked bricks verbatim, new bricks inside the region,
  canonical order, no collisions).
- [OURS] Writing a forced single-candidate brick in one forward pass: ~7x faster (35 s -> 4.8 s per edit without rollback).
- [OURS] Excluding floating candidates (must rest on / hang from a brick) removed all rollbacks in the smoke test: 0 regenerations in 6/6
  edits, 3.3-7.8 s each (before: 0-20 regenerations, 30-375 s). Stability here is the connectivity check only (no Gurobi licence yet).
- [OURS] Quality is mixed: sometimes a plausible new backrest, sometimes a cluster of small bricks (n=6, not an evaluation).
- [HYPOTHESIS] FIM fine-tuning (V1) improves region quality over V0; E4 will measure it.

## Positioning and physics — `physics.py` (M3b) is implemented and unit-tested on a toy table; E3b is not run, nothing below is measured on real data yet
- [HYPOTHESIS] One asset serves two uses: drop-in for indie / physics-sandbox games (skin + colliders + mass) and an editable starting
  point for studios with artists (parts + sockets + variants). Stated as use scenarios, not as validated market demand.
- [HYPOTHESIS] Because the base representation is a solid brick volume, swapping a part lets mass, centre of mass, colliders and the
  stability check be recomputed automatically (E3b will measure error, collider count, skin-to-collider gap, time).
- [AUTHORS/common knowledge] Using a simplified collision proxy plus a visual mesh is standard game practice; the dual representation
  itself is **not** claimed as novel.
- [HYPOTHESIS] Direct-generation meshes are often non-watertight; whether CoACD/voxelisation repairs them well enough is to be measured
  on the teammates' 10–20 hand-made comparison meshes, not asserted.
- Not claimed: real-time destruction cheaper than Voronoi fracture (unmeasured), generated interior materials such as growth rings
  (dataset carries colour only), a validated commercial niche, 100% stability (BrickGPT: 98.8% in distribution).

## BrickGPT (upstream) — from the paper and code
- [AUTHORS] 20×20×20 grid, 8 rectangular brick types, 21 ShapeNet categories; 98.8% stable on 250 held-out prompts; median 40.8 s/structure;
  StableLego solver (Gurobi) is used for data filtering, inference gating and evaluation.
- [OURS] Training script format: system + user (`create_instruction(caption)`) + assistant (bricks text); LoRA r=32, α=16, q/v, lr 2e-3,
  3 epochs, batch 2×4 per device (8 GPUs in the paper), max length 8192.

## Physics bookkeeping (M3b) — `brickskin/physics.py`, `tests/test_physics.py` (30 tests, toy table; not an evaluation)
- [OURS] Definitions: mass = occupied voxels x voxel volume (stud_m^3 x 1.2) x density (default 1000 kg/m^3, a game-style default for a solid body,
  not a material claim); centre of mass = mean of voxel centres; colliders = exact cover of each part's voxels by disjoint axis-aligned
  boxes, largest first; stability = connection to the ground through stud contacts (upstream's connectivity rule, re-implemented and compared
  with a naive all-pairs reference on 8 random structures) unless a solver score function is supplied; the report says which method it used.
  Connectivity is NOT the StableLego force balance.
- [OURS] `apply_variant` (swap the bricks of one part, or of an explicit brick set, and rebuild skin, parts, sockets, mass, colliders,
  stability) gives bit-identical results to building the edited structure from scratch in 3 synthetic edits on a toy table
  (same-voxel retile, taller, thinner); mass changes by exactly (changed voxels) x voxel mass; untouched parts keep mass and colliders.
- [OURS] On the toy table (192 voxels, 32 bricks) the five parts get 5 collider boxes instead of 32 bricks; removing a leg or thinning the slab
  is flagged by the connectivity check on exactly the bricks that lose their path to the ground (stated expectation, tested).
- [OURS] Skin-to-collider gap on the toy table (3000 samples per surface, voxel units): default tube 0.3 -> skin pokes out of the colliders
  by at most 0.41, colliders poke out of the skin by at most 0.71 (p95 0.41); tube 0 -> 0.27 / 0.41; tube 0.6 -> 0.48 / 0.99. Sampled maxima,
  one toy structure: E3b must repeat this on real structures before any sentence goes into the paper.
- [HYPOTHESIS] The same properties hold on real StableText2Brick structures and on BrickFill-generated variants (E3b).

## Detail layer probe (TRELLIS stage 2 on the brick skeleton) — `experiments/trellis_prep.py`, `trellis_probe.py`, `trellis_render.py` (pilot, n=4)
- [OURS] Setup: our smooth skin voxelised to the 64^3 sparse structure TRELLIS-text-xlarge expects (6.8k-13.7k active voxels), TRELLIS stage 2
  sampled on it with the object's own StableText2Brick caption; control = full TRELLIS text-to-3D with the same prompt. 4 objects (armchair,
  car, round table, sofa), one seed, no textures. Figure: `out/figures/trellis_probe.png`.
- [OURS] Result: the skeleton-conditioned mesh keeps the silhouette of our skin and adds small surface detail (cushion seams, armrest creases)
  with scratch/hole artefacts; thin legs, chair spindles, wheels and window openings that the 20^3 skeleton does not contain do not appear. The
  free generation shows them. Conclusion (pilot): the 20^3 brick skeleton, not the surface detail, limits visual quality, so a detail layer on
  top of it does not close the gap to direct 3D generation.
- [OURS] Caveats: mesh extraction is plain marching cubes on the decoder's SDF (the FlexiCubes submodule could not be fetched), sparse-attention
  uses a PyTorch SDPA stand-in for flash-attn (checked against naive attention, max error 1e-6 fp32), 4 objects and one seed only.
- [OURS] Cost: 3.5-7.4 s per skeleton-conditioned mesh, 9.6-15.6 s per free generation (RTX 5090 Laptop); 340k-910k faces before simplification.

## BrickFill V1 data and training (M4) — `experiments/build_fim_dataset.py`, `train_fim.py` (run 1 in progress)
- [OURS] FIM set built from the train split: 20,000 examples = 14,034 fill-in-the-middle (box 7,186, part 4,105, suffix 2,743) + 5,966 original
  text-to-bricks; 1,000 eval examples from the test split (no shared object). Mean 1,274 tokens per example, 40% supervised (answer only).
- [OURS] Training: continue the released LoRA (r=32, alpha=16, q/v, 3.4M trainable parameters), lr 2e-4 cosine, effective batch 8, bf16 autocast;
  about 1.3 s/step, 5.8k tokens/s, 12.2 GiB peak (RTX 5090 Laptop); 2,500 steps = 1 epoch of the 20k set.
- Results (eval loss, E4 metrics) are added here only after the run has finished.

## Engine-style import (E3 pilot): Blender 5.0 headless (pip `bpy`) — `experiments/e3_blender_import.py` (pilot, n = 4 assets)
- [OURS] All 4 `*.parts.glb` (armchair, car, round table, sofa; 6-9 parts each) import without error (median 18 ms); all 32 part meshes are
  closed and manifold with positive volume; real size 0.4-0.9 m at 5 cm per stud. Scripted designer operations (move, non-uniform scale, change
  material, parent a prop to a socket, delete a part with the others unchanged, replace a part's mesh, export and re-import) succeed 4/4 each.
- [OURS] Socket drop test (ray from just above each of the 21 sockets straight down onto the imported mesh): largest miss 1.7 cm (0.28 of a layer),
  mean 0.2-1.1 cm per asset. The headroom stored in `meta.json` agrees with the measured upward ray distance within one layer wherever the ray hits
  something (5/5 comparable sockets).
- [OURS] Defects this test exposed in earlier versions, fixed and covered by unit tests: (1) sockets sat at the mean of the exposed top cells, which for
  L/U-shaped parts or under an overhang was off the part's own face (first run: up to 0.48 m off) -> now the largest exposed patch, centre inside the patch,
  headroom recorded; (2) sockets inside sealed cavities (unreachable, invisible) are no longer emitted; (3) the carve handed all interior volume of
  hollow bodies to the largest part (the sofa's floor slab mesh contained the whole inner core) -> enclosed cavities are labelled by the nearest part first.
- [OURS] The skin is a solid outer shell: for a hollow body its volume exceeds the brick volume (sofa: 1,175 vs 778 voxels); mass and colliders follow the
  bricks (M3b definitions), so for hollow bodies mass is that of the hollow structure.
- Blender is a DCC tool, not a game engine: this is an import/edit check of the glTF structure, not an engine-native test. Godot is still untested.

## Direct-generation baseline for E3/E3b (pilot, n = 4) — `experiments/baseline_direct_mesh.py`, `colliders_ours.py`, `out/e3/`
- [OURS] The 4 free TRELLIS text-to-3D meshes (armchair, car, round table, sofa; marching-cubes stand-in for FlexiCubes, one seed) have 344k-697k
  triangles; 3 of 4 are watertight; 2 of 4 contain inward-facing internal shells (armchair 6, car 2); component counts 1-8 (armchair 7, car 8); all are
  a single undivided asset (no part structure). The asset an artist receives is one mesh without colliders, sockets or mass.
- [OURS] CoACD 1.0.14 (threshold 0.05) on a 20k-triangle decimation: 14 / 120 / 36 / 21 convex hulls in 7.2 / 23.4 / 14.3 / 16.4 s (armchair / car / table / sofa).
- [OURS] Our merged box colliders for the same four objects (from the brick structures): 85 / 74 / 43 / 39 boxes in 0.03-0.05 s, versus 157 / 123 / 157 / 120 bricks.
  So in this pilot our box count is NOT smaller than CoACD's hull count for 3 of 4 objects (smaller for the car); the difference is time (milliseconds vs seconds)
  and structure (boxes are grouped per part and only the swapped part is recomputed after an edit; CoACD hulls have no part association and need a full rerun).
- [HYPOTHESIS] These relations hold beyond 4 objects; E3b must repeat the comparison with the teammates' 10-20 direct-generation meshes (other generators, real
  FlexiCubes meshes) before any general statement.

## Related work and overlap (checked 2026-10-29 with a limited web search; "not found" is not "does not exist")
- [AUTHORS] TRELLIS.2 (github.com/microsoft/TRELLIS.2): 4B-parameter image-to-3D model, O-Voxel ("field-free" sparse voxels, handles open and non-manifold
  surfaces and enclosed interiors), GLB with PBR (base colour, roughness, metallic, opacity), 512^3-1536^3. Its README does not mention parts or sub-meshes,
  editing or inpainting, physics, colliders, mass or destruction. A pasted claim that TRELLIS.2 splits assets into separate parts and supports block editing
  natively has no support in the README and is not used.
- [AUTHORS] Local editing with preservation already exists on TRELLIS (first generation): VoxHammer (arXiv 2508.19247; inversion + feature/KV replacement in
  the preserved region) and Nano3D (arXiv 2510.15019, ICLR 2026; FlowEdit + Voxel-Merge / SLat-Merge, no masks, Nano3D-Edit-100k). Both preserve unedited regions
  approximately in a continuous latent space. Region-locked editing is therefore NOT our novelty as an idea.
- [AUTHORS] Part-aware generation exists: OmniPart (SIGGRAPH Asia 2025), PartCrafter, PartPacker, CubePart (arXiv 2605.28763), MMPart. Separable parts are not our novelty.
- [AUTHORS] Physics-grounded / simulation-ready asset generation exists: PhysX-3D / PhysXGen (NeurIPS 2025), PhysX-Anything (arXiv 2511.13648; URDF/XML with density, scale,
  joints), PhysX-Omni (2026). Generating physical attributes is not our novelty.
- [HYPOTHESIS] What remains specific to this project: the combination in a discrete, verifiable representation -- brick-exact preservation of everything outside the region
  (unit-tested), post-edit recomputation of mass / centre of mass / colliders / stability, and an engine-editable part + socket + variant pipeline driven by a small local model.
  This is a difference in representation and guarantees, not a new problem; the paper must say so.
- Visual quality is not competitive: the 20^3 brick skeleton limits it (see the TRELLIS probe above). Do not claim better 3D generation.

## E3 (Blender 5.0 headless, n = 40 held-out structures) — `experiments/e3_export_many.py`, `e3_blender_import.py`, `out/e3/blender_import40.json`
- [OURS] 40 unique test objects (seeded permutation, >= 60 bricks; parts = unions of whole bricks, role tags from `roles.py`) exported to `*.parts.glb` and imported
  into Blender 5.0.1 (pip `bpy`) headless: import 40/40 (median 18 ms); 256/256 part meshes closed and manifold, all 40 assets with positive volume; median 6.5 parts,
  3.5 sockets and 45.7k triangles per asset (not low-poly: LOD is still needed for game use). Every scripted designer operation succeeds 40/40: move a part, non-uniform
  scale, change material, parent a prop to a socket, delete a part with all others unchanged, replace a part's mesh, export and re-import (median 77 ms).
- [OURS] Socket drop test: 132 sockets, all 132 hit the imported mesh; the worst per-asset miss is 2.5 cm (0.42 of a layer), median of the per-asset worst 1.1 cm.
  The `headroom` stored in `meta.json` (free layers above the socket, minimum over the cells under it) is a conservative lower bound: 0 of 32 comparable sockets
  claim more free height than the ray measures (beyond one layer of slack).
- [OURS] This is an import/edit check in a DCC tool, not an engine-native test; physics behaviour in an engine (dropping a rigid body on the colliders) is not tested yet.
- [HYPOTHESIS] The parts correspond to what a designer would call parts (E2, teammates' labels) and role tags are right (E2); neither is measured.

## UV0 for parts (optional export) — `export_gltf.unwrap`, `uv_stats`, `tests/test_uv_export.py`, `experiments/e3_export_many.py --uv`
- [OURS] `export_asset(..., uv=True)` also writes `<name>.parts.uv.glb`: every part unwrapped with xatlas (UV0, charts packed in the unit square; vertices on chart
  seams are duplicated, triangles and geometry unchanged: tested, area equal, geometrically closed after merging seam vertices). The plain `parts.glb` has no UVs and keeps
  the flat material colours.
- [OURS] On the 256 parts of the 40 held-out assets: UV coverage of the unit square median 0.69 (5th percentile 0.59); texel-density coefficient of variation (3D area / UV
  area per triangle) median 0.09, 95th percentile 0.42; 784 degenerate UV triangles in total (about 0.04% of the triangles). 0.1 s to 0.6 s per part.
- Not measured: how an actual PBR texture looks on these UVs, UV-seam visibility, import of the UV version in an engine. Blender's closed-manifold check must merge seam
  vertices for the UV version (the plain version is closed without merging).

## LOD — `brickskin/lod.py`, `experiments/lod_test.py`, `e3_export_many.py --lods` (re-run 2026-10-29)
- [OURS] Quadric decimation of the whole skin, 40 unique test objects with >= 90 bricks: to 8,000 / 3,000 / 1,000 faces every result is closed and manifold (100%),
  the mean fraction of voxel centres lost is 0.00% / 0.00% / 0.03%, the Hausdorff distance to the full skin is 0.014 / 0.038 / 0.124 voxel units at the median
  (95th percentile 0.023 / 0.060 / 0.281), 0.03-0.04 s per decimation. Figure: `out/figures/lod_test.png` (a basket; the columns are the same object at decreasing face counts).
- [OURS] Parts LODs (decimate the whole skin, then carve): all part meshes stay closed in 40/40 assets at every level, but the total number of part triangles is larger
  than the skin target because both sides of every part interface carry cap triangles: median 13.4k / 6.9k / 3.7k (x1.7 / x2.3 / x3.7 of the 8,000 / 3,000 / 1,000 target),
  95th percentile 35.7k / 13.8k / 7.2k; the full-resolution parts total a median 45.7k triangles against 40.6k for the baked skin. A per-part triangle budget (or
  simplified caps) is needed before the parts can be called low-poly.

## Low-poly / polyhedral look (pilot, 6 objects) — `experiments/lowpoly_gallery.py`, `out/figures/lowpoly_gallery.png`
- [AUTHORS] Compact "artist-like" mesh generation exists: MeshGPT (CVPR 2024, arXiv 2311.15475), MeshAnything (ICLR 2025, arXiv 2406.10163; hundreds of times fewer faces than
  dense extraction), DeepMesh and others; PolyGen was the first autoregressive mesh transformer. Commercial text-to-3D tools offer Low Poly modes (e.g. Sloyd preset around
  5,000 triangles; vendor information). TRELLIS / TRELLIS.2 outputs are dense meshes (our probe: 344k-697k faces) and their README does not mention low-poly topology.
  Low-poly generation is therefore NOT an empty niche and is not our research contribution; it can be a target look / output mode.
- [OURS] Plain quadric decimation of the default skin (chair, table, car, sofa, basket, bowl; first structure of each category in a seeded order, not selected by quality):
  at 3,000 / 1,000 / 400 faces every mesh is closed and manifold; Hausdorff deviation to the full skin 0.02-0.04 / 0.05-0.10 / 0.12-0.33 voxel units (1 voxel = 5 cm).
  Flat shading at 400-1,000 faces gives a deliberate faceted look in which the objects stay recognisable; thin features (table apron, bowl rim) degrade at 400 faces.
- [HYPOTHESIS] Viewers prefer the faceted look to the smooth "blob" for low-resolution sources (needs the teammates' 2AFC study). Edge-preserving, planarity-aware simplification and a
  per-part triangle budget (parts currently total x1.7-3.7 of the skin target) are not implemented.

## Who offers physical attributes? (search 2026-10-29; secondary summaries, to be checked against the papers; "not found" is not "does not exist")
- [AUTHORS] PhysXGen / PhysX-3D (NeurIPS 2025, arXiv 2507.12465) builds on the pretrained TRELLIS and adds a physics latent branch: it predicts absolute scale, material,
  affordance (and kinematic / density annotations obtained with a VLM and checked by humans) for a generated asset; PhysX-Anything (arXiv 2511.13648) exports simulation-ready
  URDF/XML. The physical-attributes idea therefore has a TRELLIS-based prior work. Their quantities are LEARNED PREDICTIONS about materials, scale and affordances.
- [AUTHORS] Low-poly mesh generators (MeshGPT, MeshAnything, DeepMesh): no mass / collider / stability output found; MeshAnything only argues that far fewer faces make simulation
  cheaper. Sloyd: no collision-mesh or LOD-chain export found (GLB / OBJ / STL, a LOD slider, a Low Poly preset around 5k triangles); collisions are added with third-party add-ons.
  Meshy: formats GLB / FBX / OBJ / STL / USDZ / 3MF and rigging; no collider or physics documentation found (one marketing claim of colliders in its Unity plugin).
- [HYPOTHESIS] What stays specific to our physics: quantities COMPUTED exactly from solid brick voxels (mass = voxels x density with a default density, centre of mass, per-part box
  colliders), assembly stability (stud connectivity; StableLego once licensed) and automatic recomputation after an edit. We do not model materials, affordances or kinematics,
  and our density is a stated default, not a prediction.
- Overlap with TRELLIS-based work, summarised: local editing (VoxHammer, Nano3D), separable parts (OmniPart) and physical attributes (PhysXGen) each have a TRELLIS-based prior work.
  Only the combination in a verifiable discrete representation is ours.

## Edit locality of the skin (pilot, 50 real E4 edits) — `experiments/seam_drift.py`, `out/e3/seam_drift*.json`
- [OURS] Setup: 50 connected V0 / V0-fine-tuned / V1 edits (seed 0; original structure -> locked bricks + generated region), default skin before and after; points on the OLD skin
  that belong to locked bricks (nearest old voxel unchanged) are binned by their distance to the nearest voxel whose occupancy changed; drift = distance from the point to the NEW skin
  (voxel units; 1 voxel = 5 cm). In an engine the parts that are not swapped keep their old meshes, so this is the step a swapped-in part would meet.
- [OURS] Default pipeline: 0-0.5 voxel from the edit median 0.51 (95th percentile 1.02, max 1.4); 1-2 voxels median 0.10 (p95 0.60); 2-3 voxels median 0.011 (p95 0.11);
  3 or more voxels away median 0.000 but p95 0.041, 4.2% of the points moved more than 0.05 voxel and the maximum is 0.205 voxel (about 1 cm). So an edit moves the skin
  everywhere, slightly: a part the artist has already touched would not stay identical.
- [OURS] Without the global volume-matching iso shift (`SkinConfig(match_volume=False)`) the far field is nearly still: at 3 or more voxels p95 0.003, p99 0.014, max 0.121, 0.0% above
  0.05 voxel; the remaining influence radius is about 3 voxels. Near the edit the drift is unchanged (0.51 median), because the geometry there really changes.
- [HYPOTHESIS] A local re-skin (recompute only inside an edit window at least as wide as the influence radius, keep every vertex outside it bit-identical) removes the global drift
  at the price of a small volume mismatch; seam compatibility of a swapped part and the visual continuity at the window boundary are not implemented or measured yet.

## Where the time goes in an asset update (smoke test, 16 random valid swaps on 4 real structures; NOT BrickFill variants, so a pilot) — `experiments/e3b_physics.py`
- [OURS] A part swap (`apply_variant`: skin, carve, sockets, mass, colliders, connectivity) takes 0.70 s median, the same as building the edited asset from scratch (0.70 s): skin
  smoothing 475 ms + carving 185 ms (about 94%), sockets 0.8 ms, mass < 0.1 ms, colliders of the changed part 0.6 ms (max 5.7 ms), connectivity 0.4 ms. Only mass and colliders of the
  untouched parts are reused; skin and carve are recomputed globally, so there is NO measurable incremental speed-up yet, and the physical quantities themselves cost about 2 ms.
- [OURS] The 0.03-0.05 s figure is the time to merge box colliders for a WHOLE asset from scratch (0.027-0.047 s on 4 objects), not the time of an edit update. Against CoACD on the 4
  dense TRELLIS meshes (7.2-23.4 s, decimated to 20k triangles, threshold 0.05) the per-object ratios are 239x, 626x, 301x, 602x; the tasks differ (convex hulls of a dense mesh vs a box cover of a
  coarse voxel body), our box count is not smaller for 3 of 4 objects, V-HACD was not run, and CoACD was not run on our own meshes.
- [OURS] The generation step of an edit is not interactive: partial E4 runs (GPU shared by several processes) average roughly 14 s (V1) to 29 s (V0) per edit; the prefix-regeneration
  baseline about 160 s. Connectivity after the edit (within 5 regenerations): about 90-95% of trials in the partial runs, not 100%.
- Connectivity is not the StableLego force balance; "solver-free" is a consequence of the missing licence, not an advantage to claim.

## Compute and "has nobody done local recomputation?" (search + measurements 2026-10-29; secondary summaries, to be checked against the papers)
- [AUTHORS] TRELLIS (arXiv 2412.01506): models up to 2B parameters, trained on 500K curated assets (Objaverse(XL), ABO, 3D-FUTURE, HSSD, Toys4k); GPU type / hours not found in the sources
  read, so no training-cost number may be quoted. BrickGPT model card (Hugging Face cmu-gil/LegoGPT): LoRA (rank 32) on Llama-3.2-1B-Instruct, 3 epochs, global batch 64, lr 2e-3; compute
  listed as 8x RTX A6000 and 0.5 hours (unclear whether wall-clock or GPU-hours; verify against the paper).
- [OURS] Our V1 run-1 (continued LoRA, 2,500 steps, effective batch 8): about 1 hour on one RTX 5090 Laptop GPU (11.7 min + 46.4 min after the pause), 14.6 GiB peak allocated memory.
- [OURS] Inference on the same GPU: TRELLIS free text-to-3D 9.6 / 14.5 / 11.6 / 15.6 s (4 objects, GPU otherwise idle). BrickFill edit time in the partial E4 runs, GPU shared by 3-4 processes (so only
  indicative): median 10.7 s (V1, n=160), 15.8 s (V0, n=64), 18.2 s (V0 fine-tuned, n=86), mean 17-36 s because failed repairs take minutes; full regeneration median 34 s (n=8).
  No inference-time advantage over TRELLIS can be claimed; the outputs also differ by orders of magnitude in fidelity, so "lower compute" is a background fact, not a contribution.
- [AUTHORS] Local recomputation with the rest left alone is established practice: voxel game engines mark changed chunks dirty and re-mesh only those (neighbours when a border block changes; sources
  are developer articles and forum posts, not papers); VoxHammer and Nano3D keep the unedited region of a TRELLIS asset consistent (VoxHammer reports Chamfer 0.012 and masked PSNR 41.68 on its
  Edit3D-Bench per a secondary summary, and a runtime comparison whose numbers were not retrieved). The mechanism is therefore not novel; only exactness, hard validity checks and the combination are ours.

## How meaningful are the parts? (geometric proxies on the 40 exported assets + an unselected visual check; human labels are still missing, E2)
- [OURS] The decomposition (`parts.box_decomposition`, then bricks join the part holding most of their voxels) is a deterministic rule: peel off the largest axis-aligned box inside the remaining voxels,
  attach leftovers, merge small / low-fill pieces. It uses no learned model and no semantic information, and it is not k-means or Voronoi clustering.
- [OURS] Proxies on the 40 held-out assets (the first 40 of a seeded permutation: 32 furniture, 8 vehicles, no containers): median 7 parts (furniture) / 6 (vehicles); median fill of a part's bounding
  box 0.57 / 0.47; only 14% / 0% of the voxels lie in near-box parts (fill >= 0.85); 31% / 17% of the parts carry a role tag. These say how irregular the parts are, NOT how semantically correct.
- [OURS] Visual check of the first 12 assets in that order (`out/figures/parts_first12.png`, nothing selected): table tops, seats, chair and table legs usually come out as their own parts; chair backs, aprons,
  arms and sofa / car bodies are often cut into patches; on bowls, jars and mugs (separate gallery) the parts are patches without a recognisable meaning.
- Consequence: semantic parts are NOT claimed. Part quality is category-dependent and is measured in E2 against the teammates' labels; the editing unit for variants should be a user-selected region,
  with the automatic parts as a default suggestion.

## Coarse part level (default since 2026-10-29) — `brickskin/coarse.py`, `experiments/parts_levels.py`, `out/figures/parts_fine_vs_coarse.png`
- [OURS] `coarsen_parts` joins touching fragments of the same role, keeps primitives (role-tagged or box-like and not small), turns each connected group of the remaining patches into one
  part and lets tiny parts join their neighbour. `initial_brick_parts(level='coarse')` is now the default; `level='fine'` keeps the earlier decomposition.
- [OURS] Effect on 40 held-out assets (first 40 of the seeded order, 32 furniture + 8 vehicles): parts median 6.5 -> 5.0 (90th percentile 10 -> 7); median bounding-box fill of a part 0.55 -> 0.63;
  share of voxels in near-box parts 8% -> 9% (barely changed); parts with a role tag 25% -> 50%; smallest part median 3.3% -> 5.9% of the object; leg-tagged parts 38 -> 38 (none lost).
- [OURS] It is a modest clean-up, not a fix: ornate or curved objects stay patchy and small real parts can still be absorbed (in the 4-legged ornate chair of the figure two thin legs were
  merged into the body). No claim about semantic correctness; E2 decides. Automatic parts are region proposals; the editing unit of BrickFill is a user-selected region.
- [OURS] Blender n=40 with the coarse level: import 40/40; 177/177 part meshes closed and manifold; all 7 scripted operations succeed on all assets; 99/99 sockets hit, worst miss 2.5 cm;
  0 of 23 comparable sockets violate the headroom lower bound; median 5 parts, 2 sockets and 44.3k part triangles per asset. (The earlier n=40 run used the fine level: 256 parts.)

## BrickFill E4 partial: V1 final (240 trials, 40 structures x 3 region modes x 2 seeds, regeneration cap 5)
- [OURS] V1 (FIM prompt): locked bricks preserved 100%; connected after the edit 76.2% (Wilson 95% CI 70-81%; box regions only 55.0%, part regions 85.0%, suffix regions 88.8%); region IoU 0.270, exact F1 0.081;
  mean 1.45 regenerations, mean 17.7 s per trial. V0 / V0-fine-tuned / retrieval are still running or being summarised; do not quote comparisons before the common-case table exists.
