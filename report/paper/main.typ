// BrickFill paper draft. Build: `make -C report paper` (typst). Red [TODO ...] marks anything not measured yet.
// Rules for this file: no number without a source in report/claims_ledger.md; every claim tagged there as OURS / AUTHORS / HYPOTHESIS.
#set document(title: "BrickFill: Local Editing of Brick Assemblies under Global Physical Constraints")
#set page(paper: "a4", margin: (x: 2.2cm, y: 2.4cm), numbering: "1")
#set text(font: ("Libertinus Serif", "Noto Serif CJK TC"), size: 10pt)
#set par(justify: true, leading: 0.62em)
#set heading(numbering: "1.1")
#show heading.where(level: 1): set text(size: 12pt)
#show heading.where(level: 2): set text(size: 10.5pt)
#show figure.caption: set text(size: 9pt)
#let todo(body) = text(fill: rgb("#b3261e"))[\[TODO: #body\]]

#align(center)[
  #text(size: 16pt, weight: "bold")[BrickFill: Local Editing of Brick Assemblies \ under Global Physical Constraints]
  #v(4pt)
  #text(size: 10pt)[#todo[authors, affiliation] \ National Yang Ming Chiao Tung University]
]

#v(6pt)
*Abstract.* Autoregressive language models can now generate physically stable brick structures from text, but a generated structure cannot be edited locally:
changing one part means regenerating everything. We study _local editing under global physical constraints_: given a brick structure, a selected region and a
prompt, regenerate only the bricks of the region so that every other brick stays exactly as it was and the result is collision-free and connected to the ground
(stable, where a solver is available). We present BrickFill, a decoding procedure that writes the locked bricks into the context and samples the region's bricks
from a small language model restricted to valid candidates, compare it with a fill-in-the-middle fine-tuning of the released BrickGPT model and with regeneration and
retrieval baselines #todo[one sentence of headline results from E4: validity, preservation, fidelity; the current partial runs favour training-free decoding over the
fine-tuned prompt format]. An edit is useful in a game pipeline only if the rest of the asset stays put, so we also study the update loop: we measure how far the
smooth skin of unedited parts drifts after an edit, make the update local #todo[local re-skin: not implemented yet] and recompute mass, centre of mass and box colliders exactly. We
also report a negative result: a high-fidelity detail layer built on a 3D generator cannot close the quality gap, because the $20^3$ brick skeleton limits what it can express.

= Introduction

Brick-built structures are a convenient testbed for generative models that must respect physics: every output is a discrete assembly whose validity (no overlaps,
connections to the ground, force balance) can be checked. BrickGPT @brickgpt generates such structures from text by next-brick prediction with a stability check and
rollback. It cannot, however, change a part of an existing design while keeping the rest: the user must regenerate the whole structure.

Local editing with preservation of the unedited region is well studied for continuous 3D representations @voxhammer @nano3d. These methods keep the unedited region
only approximately and offer no physical guarantee. In a brick assembly both can be made exact: the locked bricks can be written verbatim and the result can be
checked. We therefore ask: *how well can a small language model edit a region of a brick structure when everything outside it must not change and the whole must
stay physically valid?*

*Contributions.* (1) We formulate region-level editing of brick assemblies and a benchmark protocol on held-out structures that measures preservation, validity,
fidelity, diversity and time against regeneration, prefix-locked regeneration and retrieval baselines (Sec. 4). (2) BrickFill decoding keeps all locked bricks verbatim by
construction and needs no rejection sampling; we compare training-free decoding with a fill-in-the-middle fine-tuning #todo[E4 result and analysis; if the fine-tuning does not
help, report it as a negative result] (Sec. 3.2, 3.3). (3) An edit-stable asset update: measured drift of unedited skin after an edit, a local update with a bounded influence radius
#todo[implement and measure], exact recomputation of mass, centre of mass and box colliders, and a connectivity-based validity check (Sec. 3.4, 5). (4) Evidence that the result
imports and edits in a DCC tool (Blender, 40 held-out objects) and a negative result on adding detail with a 3D generator (Sec. 5). We do not claim that region editing, separable
parts or physical attributes are new ideas in 3D generation (Sec. 2), nor lower compute than TRELLIS, nor better visual quality; our claim is limited to their exact, verifiable
counterpart on brick assemblies and to measuring what an edit does to the rest of the asset.

= Related Work

*3D generation and editing.* TRELLIS @trellis and its successor TRELLIS.2 @trellis2 generate high-fidelity assets from images (and text, for the first version).
VoxHammer @voxhammer and Nano3D @nano3d edit a region of a TRELLIS asset without training and preserve the rest in latent space, approximately. Part-aware generators
such as OmniPart @omnipart and PartCrafter @partcrafter produce separable part meshes. PhysX-Anything @physxanything produces simulation-ready assets with physical
attributes. Our work differs in representation, not in aim: brick assemblies allow exact preservation, a hard validity check and exact recomputation of mass and
colliders, at a far lower visual fidelity (Sec. 5.3).

*Brick structures.* BrickGPT @brickgpt introduces StableText2Brick (47k stable structures over 21 ShapeNet categories) and generates stable structures by
autoregressive prediction with physics-aware rollback; stability is computed with the StableLego analysis @stablelego. #todo[verify and cite further brick-generation
work found in the literature check: BrickAnything, BrickNet, STABLE, BrickWright; none of the ones we found performs region editing, but the search was limited].

= Method

== Problem setting

A structure is a set of bricks $B = {b_1, ..., b_n}$ on a $20^3$ grid; each brick has one of 14 oriented footprints (8 types), height one, and a position. Bricks are
listed in a canonical order (z ascending, then x descending, then y descending), the order BrickGPT was trained on. A region is an axis-aligned box $R$. A brick belongs
to the region if its centre voxel lies in $R$; all others are *locked*, $L$. The editable voxel mask $M$ is the box plus the voxels of the region's bricks, minus every
voxel of a locked brick (so no brick is ever cut). An edit returns $L union N$ where $N$ is a set of new bricks inside $M$ such that (i) $L$ is unchanged, (ii) bricks do
not overlap, (iii) every brick is connected to the ground through stud contacts, and, when a solver is available, (iv) the StableLego analysis finds no unstable brick.

== BrickFill-V0: constrained decoding with the released model

The model writes bricks as text, ten tokens per brick. At every step we form the set of candidate bricks: all bricks that fit entirely into the free part of $M$, whose
canonical key lies after the last emitted brick, and (V0 only) before the next locked brick, plus that locked brick itself. A trie over the token sequences of the
candidates is sampled token by token with the model's own probabilities (temperature as in BrickGPT) while the key-value cache advances, so no candidate is ever
rejected. Choosing the locked brick means "no more region bricks before it"; the model alone decides how much to build. Locked bricks are therefore emitted
verbatim, in order. Candidates that would float (no brick below or above their footprint) are removed, which makes BrickGPT's rollback rarely necessary; a remaining
unstable result is repaired as in BrickGPT by keeping the new bricks before the first unstable one and regenerating the rest. #todo[ablation: with / without the support
filter and rollback; numbers from E4]

== BrickFill-V1: fill-in-the-middle fine-tuning

For V1 the prompt contains the caption, the locked bricks (canonical order) and the region box, and the answer is the region's bricks, so only region bricks pass
through the model. Training examples are built automatically from the 42,604 training structures by masking a random box (50%), everything above a layer (20%) or a
part of the box decomposition (30%); a further 30% of the examples are the original text-to-structure task. We continue training the released LoRA (rank 32, $alpha = 16$,
query and value projections) with learning rate $2 dot 10^(-4)$, effective batch 8, one epoch over 20,000 examples; the loss is taken on the answer only. #todo[table:
eval loss before / after on 200 + 200 held-out examples (0.469 to 0.294 for fill, 0.198 to 0.182 for the original task), ledger entry "BrickFill V1"]

== From an edited structure to an engine-ready asset

*Skin.* The bricks are wrapped by a closed, manifold mesh: the occupancy grid is padded with ghost layers, a clamped Gaussian field is upsampled by an odd factor so that every
voxel centre lies on the fine grid, marching cubes extracts the surface, and a mesh-space Laplacian smoothing is applied with a per-vertex displacement bound (the
"tube") that is the real boxy-to-round dial; one-voxel-thin features are protected. *Parts.* The occupied voxels are decomposed by repeatedly taking the largest
axis-aligned box and merging small remainders; every brick joins the part holding most of its voxels, so parts are unions of whole bricks. The skin is carved into closed
part solids by exact Boolean intersections that tile it. Enclosed cavities are labelled by their nearest part. *Sockets, roles, colliders.* Each part gets a socket
on its largest exposed top face and, if simple geometric rules apply, a role tag (leg, seat, top, back, arm, base); the rules are unvalidated heuristics. A part's voxels are
covered exactly by disjoint axis-aligned boxes (largest first). *Physics after an edit.* `apply_variant` swaps the bricks of a part and recomputes skin, parts, sockets,
mass (occupied voxels times voxel volume times a default density), centre of mass, colliders (only for the changed part) and a connectivity check; the test suite compares the
result with building the edited structure from scratch.

= Experimental setup

*Data and cases.* StableText2Brick, test split, unique objects only (the split is by object; each object appears with two layouts, so statistics are per unique object).
Cases are drawn from a seeded permutation of unique test objects with at least 60 bricks; for each structure one region per mode: a random box around a brick, everything above
a layer ("suffix"), or the bounding box of a part of the decomposition; regions hold 5%--70% of the bricks. The original bricks of the region are the ground truth for the
original caption. *Methods.* V0 and V1 (ours); *full* regeneration from the caption; *prefix* (lock the canonical prefix before the first region brick and regenerate the
rest); *retrieve* (paste the region of the best context-matched, compatible same-category training structure; no model). All model-based methods use the same constrained
decoding and rollback, so they differ only in what is locked and what the model sees. *Metrics.* Preserved (fraction of locked bricks present verbatim), connected to the
ground (not the StableLego verdict: no Gurobi licence yet #todo[replace by solver stability]), region IoU with the original, exact brick F1, seconds, diversity across seeds.

= Results

#todo[E4 table (methods x modes), significance (paired bootstrap), ablations, examples figure; produced by `experiments/e4_fill_eval.py --summary-only --common_only`.]

== Asset pipeline

*Skin.* On the 2,851 unique test objects our skin is closed and manifold for all objects (Wilson 95% CI 99.9--100%), against 79.6% for the raw voxel surface; with the default
bound 24 of 2,851 objects lose any voxel centre (at most 1.23% of an object's voxels) and the median cost is 0.9 s per object. #todo[table from E1 summary]

*Engine-style import.* 40 held-out structures exported as part hierarchies import into Blender 5.0 headless without error (40/40); 256/256 part meshes are closed and manifold;
seven scripted designer operations succeed on all assets; a ray test puts 132/132 sockets on the mesh, the worst miss is 2.5 cm at 5 cm per stud. This checks the glTF
structure in a DCC tool and is not an engine-native test. #todo[teammates' Godot / Unity / Unreal import checklist]

*Physics after a swap.* #todo[E3b table from BrickFill variants: mass and centre-of-mass difference to a from-scratch build, collider counts, skin-to-collider gap, connectivity
verdict, time; the pilot on four objects found merged box colliders not fewer than CoACD hulls for three of four objects, but about 500 times faster]

== A negative result: a detail layer on a 3D generator

We voxelised our skin to the $64^3$ sparse structure TRELLIS expects and sampled its second stage on it with the object's own caption. The result keeps the silhouette of the skin and adds
small surface detail with artefacts, while unconditioned TRELLIS produces thin legs, wheels and spindles that a $20^3$ skeleton cannot contain. In this pilot (4 objects, one
seed, marching cubes in place of FlexiCubes) the skeleton, not the surface detail, limits the visual quality.

= Limitations

Resolution $20^3$ and 21 categories; stability is connectivity unless a solver licence is available (#todo[state final]); regions are boxes; the part decomposition and
role tags are rule-based and unvalidated until compared with human labels (#todo[E2]); no engine-native or in-engine physics test; visual quality far below direct 3D generation;
the related-work search was limited; evaluation sizes are small #todo[state n]; the retrieval baseline pastes from the training set of the same category.

#bibliography("refs.bib", style: "ieee")
