"""A fixed-shape, absolute-slot target for Qwen3, batch size one.

Both a one-token step and a four-proposal verification score five rows.
The static attention mask permits only keys through a row's absolute index.
A row's physical slot equals that index modulo five, across all call layouts.
"""

from __future__ import annotations

import numpy as np
import torch
from transformers import StaticCache

from src.engine import Decoder


class AlignedDecoder(Decoder):
    width = 5

    def __init__(self, net, capacity=640):
        super().__init__(net)
        cfg = net.config
        if (
            cfg.model_type != "qwen3"
            or cfg._attn_implementation != "sdpa"
            or set(cfg.layer_types) != {"full_attention"}
        ):
            raise ValueError("This scorer requires a full-attention Qwen3 SDPA model")
        self.capacity = min(int(capacity), cfg.max_position_embeddings)
        self.keys = torch.arange(self.capacity, device=self.device)
        self.live = 0

    def length(self):
        return self.live

    def _score(self, ids, positions, keep):
        # The physical row order is generally not causal. Supply the entire
        # absolute-index mask to the pinned Qwen3 attention implementation.
        allow = self.keys[None, :] <= positions[:, None]
        out = self.net(
            input_ids=ids[None, :],
            position_ids=positions[None, :],
            cache_position=positions,
            attention_mask={"full_attention": allow[None, None, :, :]},
            past_key_values=self.cache,
            use_cache=True,
            logits_to_keep=keep,
        )
        return out.logits[0]

    @torch.inference_mode()
    def begin(self, prefix):
        if not prefix or len(prefix) - 1 + self.width > self.capacity:
            raise ValueError("Out-of-range prefix")
        self.cache = StaticCache(config=self.net.config, max_cache_len=self.capacity)
        self.committed = len(prefix)
        self.live = self.committed - 1
        self.pending = [int(prefix[-1])]
        self.last = []
        if self.live:
            self._score(
                torch.tensor(prefix[:-1], device=self.device),
                self.keys[: self.live],
                1,
            )

    @torch.inference_mode()
    def probabilities(self, extra=(), temperature=1.0):
        start = self.committed - 1
        if (
            self.live != start
            or len(self.pending) != 1
            or len(extra) >= self.width
            or start + self.width > self.capacity
        ):
            raise ValueError("Bad shape or reserved cache capacity exceeded")
        tokens = self.pending + list(extra) + [0] * (self.width - 1 - len(extra))
        # Reorder before passing the input tensor. Keep the same physical
        # row through all layers, including the unembedding and softmax.
        indices = [(i - start) % self.width for i in range(self.width)]
        ids = torch.tensor([tokens[i] for i in indices], device=self.device)
        positions = torch.tensor([start + i for i in indices], device=self.device)
        logits = self._score(ids, positions, self.width)
        prob = torch.softmax(logits.double() / temperature, -1)
        first = start % self.width
        prob = torch.roll(prob, -first, 0)[: 1 + len(extra)].cpu().numpy()
        if not np.isfinite(prob).all():
            raise ValueError("Non-finite model output")
        self.live = self.committed + len(extra)
        self.pending = []
        self.last = list(extra)
        return prob

    def commit(self, outcome):
        k, final = outcome
        if not 0 <= k <= len(self.last) or self.pending:
            raise ValueError("Invalid matched prefix")
        # Slots past the logical end may hold stale keys. They are masked
        # until overwritten at the next step, even after a zero match.
        self.live = self.committed + k
        self.committed = self.live + 1
        self.pending = [int(final)]
        self.last = []

    def draft(self, *args, **kwargs):
        raise ValueError("AlignedDecoder is a target scorer")
