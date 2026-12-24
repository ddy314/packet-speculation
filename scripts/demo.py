"""One complete exchange, including the previous commitment and a real byte stream.

The mock client and server implement two different, prefix-dependent language
models on the same six tokens. Replace their local row providers with model
conditionals to use the equivalent exchange in a decoder.
"""

from __future__ import annotations

import argparse

import numpy as np

from src.exchange import finish, get_upload, send, unpack
from src.grid import grid
from src.link import seeds
from src.protocol import Outcome
from src.race import rng_for


class Client:
    vocab = 6

    def __init__(self, prefix):
        self.prefix = list(prefix)

    def draft(self, length, select):
        last = self.prefix[-1]
        ids, records = [], []
        for j in range(length):
            prob = np.roll(np.array([0.31, 0.27, 0.16, 0.12, 0.09, 0.05]), last)
            last, record = select(prob, j)
            ids.append(last)
            records.append(record)
        return ids, records


class Server:
    def __init__(self, prefix):
        self.prefix = list(prefix)
        self.previous = None

    def respond(self, mode, upload, public, private):
        old, xs, info = unpack(mode, upload, 6)
        if self.previous is not None:
            self.prefix.extend(old.emitted(self.previous))
        self.previous = xs
        rows = []
        for j, last in enumerate([self.prefix[-1], *xs]):
            prob = np.roll(np.array([0.19, 0.42, 0.13, 0.05, 0.12, 0.09]), last)
            rows.append(grid(prob, rng_for(private, 34, j)))
        answer, rescue = send(mode, rows, xs, info, upload, public, private)
        if rescue is not None:
            raise ValueError("No second exchange in this demo")
        return answer


def run(mode, seed, limit):
    client, server = Client([0]), Server([0])
    old = Outcome(0, 0)
    sent = received = 0
    calls = 0
    while len(client.prefix) - 1 < limit:
        public, client_tape, server_tape = seeds(seed, calls)
        msg, proposed, local, score = get_upload(mode, client, old, public, client_tape)
        reply = server.respond(mode, msg, public, server_tape)
        if server.prefix != client.prefix:
            raise AssertionError("Endpoints disagree on the committed text")
        old, _ = finish(mode, proposed, local, score, reply, client_tape, None, public)
        out = old.emitted(proposed)[: limit + 1 - len(client.prefix)]
        client.prefix.extend(out)
        sent += len(msg)
        received += len(reply)
        calls += 1
        if len(msg) + len(reply) > 128:
            raise AssertionError("Payload limit violated")
        print(
            f"{calls:>3}    {len(msg):>3} B up   {len(reply):>3} B down   {proposed}  ->  {out}"
        )
    print("Generated", client.prefix[1:])
    print(f"{calls} calls, {sent} bytes up, {received} bytes down")
    return client.prefix[1:]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=[
            "block_hist",
            "block",
            "block_hist_small",
            "packet",
            "small",
            "shared",
        ],
        default="block_hist",
    )
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--length", type=int, default=16)
    args = parser.parse_args()
    run(args.mode, args.seed, args.length)
