"""Small single-request engine with explicit speculative KV rollback."""

from __future__ import annotations

import numpy as np
import torch
from transformers import DynamicCache

from src.grid import grid
from src.race import rng_for


class Decoder:
    def __init__(self, net):
        self.net = net
        self.vocab = net.config.vocab_size
        self.device = net.get_output_embeddings().weight.device
        self.cache = None
        self.pending = []
        self.committed = 0
        self.last = []

    def length(self):
        return self.cache.get_seq_length()

    @torch.inference_mode()
    def logits(self, tokens, keep=1):
        ids = torch.tensor([tokens], dtype=torch.long, device=self.device)
        out = self.net(
            input_ids=ids,
            past_key_values=self.cache,
            use_cache=True,
            logits_to_keep=keep,
        )
        self.cache = out.past_key_values
        return out.logits[0]

    def begin(self, prefix):
        if not prefix:
            raise ValueError("Provide at least one input token")
        self.cache = DynamicCache(config=self.net.config)
        self.last = []
        self.committed = len(prefix)
        if len(prefix) > 1:
            self.logits(prefix[:-1])
        self.pending = [int(prefix[-1])]
        if self.length() + 1 != self.committed:
            raise ValueError("Bad prefill length")

    def probabilities(self, extra=(), temperature=1.0):
        if not self.pending or self.length() + len(self.pending) != self.committed:
            raise ValueError("Expected a committed prefix and a pending anchor")
        logits = self.logits([*self.pending, *extra], len(extra) + 1)
        self.last = list(extra)
        self.pending = []
        prob = torch.softmax(logits.double() / temperature, dim=-1).cpu().numpy()
        if not np.isfinite(prob).all():
            raise ValueError("Non-finite model output")
        return prob

    def verify(self, xs, seed, temperature=1.0):
        return [
            grid(p, rng_for(seed, 34, j))
            for j, p in enumerate(self.probabilities(xs, temperature))
        ]

    def draft(self, block, select, temperature=1.0):
        if self.length() + len(self.pending) != self.committed:
            raise ValueError("Draft out of sync")
        data = []
        self.last = []
        for t in range(block):
            logits = self.logits(self.pending)[0]
            p = torch.softmax(logits.double() / temperature, -1).cpu().numpy()
            x, record = select(p, t)
            self.pending = [int(x)]
            self.last.append(int(x))
            data.append(record)
        return list(self.last), data

    def commit(self, outcome):
        k, final = outcome
        if not 0 <= k <= len(self.last):
            raise ValueError("Invalid matched prefix")
        stop = self.committed + k
        self.cache.crop(stop)
        lag = stop - self.length()
        # Only the draft can be one token behind when every proposal matched.
        if lag < 0 or lag > 1 or (lag and k != len(self.last)):
            raise ValueError("Unexpected cached length")
        self.pending = ([self.last[-1]] if lag else []) + [int(final)]
        self.committed = stop + 1
        self.last = []

    def single(self, rng):
        p = grid(self.probabilities()[0], rng)
        from src.protocol import Outcome, sample_counts

        x = sample_counts(p, rng, int(p.sum()))
        self.commit(Outcome(0, x))
        return x
