"""BrickFill on top of the released BrickGPT model. Needs torch / transformers / (optionally) Gurobi: import it only in
the `gen` environment.

`LLMSession` plugs the language model into `decode.interleaved_decode`: it builds a trie over the token sequences of the
candidate bricks and samples along it token by token with the model's own probabilities (temperature as in BrickGPT),
advancing a KV cache, so nothing has to be rejected or rolled back.
"""
from __future__ import annotations

import time

import numpy as np
import torch
from brickgpt.data import Brick as UpstreamBrick, BrickStructure
from brickgpt.models import create_instruction
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

from ..bricks import Brick, canonical_order
from .data import fill_instruction
from .decode import interleaved_decode, region_decode
from .region import box_corners, split_bricks

EOS = object()


class BrickTokenizer:
    """Token ids of a brick, `[h, 'x', w, ' (', x, ',', y, ',', z, ')\\n']`: the 10-token layout BrickGPT was trained on."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.number = {n: self._single(str(n)) for n in range(20)}
        self.times, self.lparen, self.comma, self.rparen = (self._single(s) for s in ('x', ' (', ',', ')\n'))
        self.eos = tokenizer.eos_token_id

    def _single(self, text: str) -> int:
        ids = self.tokenizer(text, add_special_tokens=False)['input_ids']
        if len(ids) != 1:
            raise ValueError(f'{text!r} is not a single token: {ids}')
        return ids[0]

    def encode(self, b: Brick) -> tuple[int, ...]:
        n = self.number
        return (n[b.h], self.times, n[b.w], self.lparen, n[b.x], self.comma, n[b.y], self.comma, n[b.z], self.rparen)

    def verify(self, bricks: list[Brick]) -> None:
        """The table-based encoding must equal what the tokenizer produces for the brick's text."""
        for b in bricks:
            assert list(self.encode(b)) == self.tokenizer(b.to_txt(), add_special_tokens=False)['input_ids'], b


class Trie:
    __slots__ = ('children', 'leaf')

    def __init__(self):
        self.children: dict[int, Trie] = {}
        self.leaf = None

    def add(self, sequence: tuple[int, ...], payload) -> None:
        node = self
        for token in sequence:
            node = node.children.setdefault(token, Trie())
        node.leaf = payload


class LLMSession:
    def __init__(self, model, tokenizer, device: str, temperature: float = 0.6, seed: int | None = None):
        self.model, self.tokenizer, self.device, self.temperature = model, tokenizer, device, temperature
        self.bricks = BrickTokenizer(tokenizer)
        self.generator = torch.Generator(device='cpu')
        if seed is not None:
            self.generator.manual_seed(seed)
        self.cache, self.logits = None, None

    def start(self, caption: str) -> None:
        self.start_prompt(create_instruction(caption))

    def start_prompt(self, user_text: str) -> None:
        messages = [{'role': 'system', 'content': 'You are a helpful assistant.'}, {'role': 'user', 'content': user_text}]
        prompt = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors='pt')
        self.cache = DynamicCache()
        self.logits = self._forward(prompt)

    @torch.no_grad()
    def _forward(self, ids: torch.Tensor) -> torch.Tensor:
        out = self.model(input_ids=ids.to(self.device), past_key_values=self.cache, use_cache=True, logits_to_keep=1)  # only the last position is needed
        self.cache = out.past_key_values
        return out.logits[0, -1].float()

    def choose(self, options: list[Brick], allow_eos: bool) -> Brick | None:
        if len(options) == 1 and not allow_eos:  # no choice (e.g. a locked brick below the region): write it in one pass
            self.logits = self._forward(torch.tensor([self.bricks.encode(options[0])]))
            return options[0]
        trie = Trie()
        for b in options:
            trie.add(self.bricks.encode(b), b)
        if allow_eos:
            trie.add((self.bricks.eos,), EOS)
        if not trie.children:
            raise RuntimeError('No valid continuation: no free space for a brick and the locked bricks are exhausted')
        node = trie
        while node.leaf is None:
            tokens = list(node.children)
            probs = torch.softmax(self.logits[tokens].cpu() / self.temperature, dim=-1)
            token = tokens[torch.multinomial(probs, 1, generator=self.generator).item()]
            node = node.children[token]
            self.logits = self._forward(torch.tensor([[token]]))
        return None if node.leaf is EOS else node.leaf


def to_upstream(bricks: list[Brick]) -> BrickStructure:
    return BrickStructure([UpstreamBrick(h=b.h, w=b.w, x=b.x, y=b.y, z=b.z) for b in bricks])


class BrickFillGPT:
    """Region-locked editing. `mode='v0'`: the released BrickGPT weights, training-free (the locked bricks are written
    into the context at their canonical place). `mode='v1'`: a fill-in-the-middle LoRA (`train_fim.py`): the locked
    bricks and the region box are in the prompt and the model writes only the region's bricks."""

    def __init__(self, model_name: str = 'AvaLovelace/BrickGPT', device: str = 'cuda', temperature: float = 0.6,
                 use_gurobi: bool = True, max_regenerations: int = 20, mode: str = 'v0',
                 tokenizer_name: str = 'AvaLovelace/BrickGPT'):
        assert mode in ('v0', 'v1')
        self.device, self.temperature, self.mode = device, temperature, mode
        self.use_gurobi, self.max_regenerations = use_gurobi, max_regenerations
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name).to(device).eval()

    def _scores(self, bricks: list[Brick]) -> np.ndarray:
        structure = to_upstream(bricks)
        return structure.stability_scores() if self.use_gurobi else structure.connectivity_scores()

    def edit(self, caption: str, bricks: list[Brick], box: np.ndarray, seed: int = 0) -> dict:
        """Regenerates the bricks centred inside `box` (bool [x, y, z]) for `caption`; all other bricks stay verbatim."""
        locked, _, region = split_bricks(bricks, box)
        return self.fill(caption, locked, region, seed, box_corners(box) if self.mode == 'v1' else None)

    def fill(self, caption: str, locked: list[Brick], region: np.ndarray, seed: int = 0,
             corners: tuple | None = None) -> dict:
        """Generates bricks inside `region` (bool mask without any locked voxel) around the `locked` bricks. V1 also needs
        the `corners` (lo, hi) of the selection box for its prompt.

        Like BrickGPT's physics-aware rollback, an unstable result is repaired by locking the new bricks before the first
        unstable new brick and regenerating the rest (at most `max_regenerations` times)."""
        start = time.perf_counter()
        session = LLMSession(self.model, self.tokenizer, self.device, self.temperature, seed)
        session.bricks.verify(locked[:20])
        if self.mode == 'v1':
            prompt = fill_instruction(caption, canonical_order(locked), *corners)
        kept_new: list[Brick] = []
        new: list[Brick] = []
        stable = False
        for attempt in range(self.max_regenerations + 1):
            if self.mode == 'v1':  # a kept prefix is written first, as the start of the answer
                session.start_prompt(prompt)
                new = region_decode(session, locked, region, prefix=kept_new, require_support=True)
            else:
                region_now = region.copy()
                for b in kept_new:
                    region_now[b.slice] = False
                session.start(caption)
                new = kept_new + interleaved_decode(session, locked + kept_new, region_now, require_support=True)
            structure = canonical_order(locked + new)
            scores = self._scores(structure)  # code convention: 0 empty, < 1 stable, >= 1 unstable
            flagged = [b for b in new if (scores[b.slice] >= 1).any()]
            stable = not flagged and not (scores >= 1).any()
            if stable:
                break
            cut = min((b.sort_key for b in flagged), default=None)
            kept_new = [b for b in new if cut is not None and b.sort_key < cut]
        return {'bricks': canonical_order(locked + new), 'new': new, 'locked': locked, 'stable': stable,
                'n_regenerations': attempt, 'seconds': time.perf_counter() - start}
