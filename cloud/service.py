"""Speculative verifier on stdin/stdout. The server loads only the target model."""

from __future__ import annotations

import argparse
import platform
import subprocess
import sys
import time
import zlib
from contextlib import redirect_stdout
from importlib import metadata

import torch

from scripts.generate import model
from src.engine import Decoder
from src.exchange import EXTRA, METHODS, send, unpack, upload_size
from src.grid import LIB
from src.link import (
    DONE,
    READY,
    REFILL,
    digest,
    elapsed,
    frame,
    read,
    receive,
    seeds,
    write,
)
from src.prompts import PAIRS
from src.protocol import put_id
from src.race import rng_for


def build_info():
    compiler = (
        subprocess.run(
            ["c++", "--version"], capture_output=True, text=True, check=True
        ).stdout.splitlines()[0]
        if LIB is not None
        else None
    )
    return {
        "python": platform.python_version(),
        "compiler": compiler,
        "cuda": torch.version.cuda,
        "numpy": metadata.version("numpy"),
        "transformers": metadata.version("transformers"),
        "bitsandbytes": metadata.version("bitsandbytes"),
    }


def synchronized():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def exchange(net, rx, tx, config, eos):
    mode = config["mode"]
    if mode not in (*METHODS, *EXTRA, "server"):
        raise ValueError(mode)
    seed = config["seed"]
    t0 = time.perf_counter()
    net.begin(config["prefix"])
    synchronized()
    profile = {"prefill": elapsed(t0), "inference": [], "server": [], "extra": []}
    write(tx, READY)
    committed = []
    if mode == "server":
        rng = rng_for(seed, 123)
        for _ in range(config["limit"]):
            t0 = time.perf_counter()
            token = net.single(rng)
            profile["inference"].append(elapsed(t0))
            committed.append(token)
            write(tx, put_id(token))
            profile["server"].append(elapsed(t0))
            if token in eos:
                break
    else:
        n = 0
        previous = None
        while True:
            first = read(rx, 1)
            if first == DONE:
                break
            if first == REFILL:
                if previous is None:
                    raise ValueError("No outstanding recovery")
                start = time.perf_counter()
                blob = zlib.compress(
                    previous.astype("<u4", copy=False).tobytes(), level=1
                )
                write(tx, len(blob).to_bytes(4, "little") + blob)
                profile["extra"].append(elapsed(start))
                previous = None
                continue
            msg = first + read(rx, upload_size(mode) - 1)
            start = time.perf_counter()
            old, xs, aux = unpack(mode, msg, net.vocab)
            if n:
                committed.extend(old.emitted(net.last))
                net.commit(old)
                if net.committed != len(config["prefix"]) + len(committed):
                    raise ValueError("Server prefix length diverged")
            public, _, private = seeds(seed, n)
            t0 = time.perf_counter()
            ps = net.verify(xs, private)
            profile["inference"].append(elapsed(t0))
            reply, previous = send(mode, ps, xs, aux, msg, public, private)
            write(tx, reply)
            profile["server"].append(elapsed(start))
            n += 1
    # The last speculative round needs no next request. The server cannot
    # assume that it knows how the client resolved that final reply.
    profile["committed"] = len(committed)
    profile["digest"] = digest(committed)
    write(tx, frame(profile))


def serve(net, rx, tx, eos, meta):
    write(tx, frame(dict(meta, eos=sorted(eos), vocab=net.vocab)))
    while True:
        request = receive(rx)
        if request is None:
            break
        if request == "ping":
            write(tx, READY)
            continue
        exchange(net, rx, tx, request, eos)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pair", choices=PAIRS)
    p.add_argument("--precision", choices=("fp16", "bf16"), default="fp16")
    p.add_argument("--aligned", action="store_true")
    p.add_argument("--nf4", action="store_true")
    opts = p.parse_args()
    precision = torch.float16 if opts.precision == "fp16" else torch.bfloat16
    from src.aligned import AlignedDecoder

    cls = AlignedDecoder if opts.aligned else Decoder
    net = cls(model(PAIRS[opts.pair][0], opts.nf4, precision, True))
    terminal = net.net.generation_config.eos_token_id
    eos = set(terminal if isinstance(terminal, list) else [terminal])
    serve(
        net,
        sys.stdin.buffer,
        sys.__stdout__.buffer,
        eos,
        {
            **vars(opts),
            "torch": torch.__version__,
            "native_grid": LIB is not None,
            "server_build": build_info(),
            "device": torch.cuda.get_device_name(),
        },
    )


if __name__ == "__main__":
    with redirect_stdout(sys.stderr):
        main()
