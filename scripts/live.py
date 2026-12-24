"""Paired live, single-request study. Each verified trial is saved before the next."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shlex
import subprocess
import sys
import time
import zlib

import numpy as np
import torch

from cloud.service import build_info
from scripts.generate import model
from src.engine import Decoder
from src.exchange import EXTRA, METHODS, finish, get_upload, reply_size
from src.grid import LIB
from src.link import (
    DONE,
    READY,
    REFILL,
    digest,
    elapsed,
    frame,
    order,
    read,
    receive,
    seeds,
    write,
)
from src.prompts import MODELS, PAIRS, ROOT, choose, keyed_seed, render
from src.protocol import Outcome, read_id
from src.race import TOTAL


def command(args):
    cmd = ["cloud/service.py", args.pair, "--precision", args.precision]
    if args.aligned:
        cmd.append("--aligned")
    if args.nf4:
        cmd.append("--nf4")
    if not args.session:
        return [sys.executable, "-u", *cmd]
    return [
        "colab",
        "ssh",
        "-s",
        args.session,
        "--",
        "cd /content/packet && env PYTHONPATH=.deps:. USE_TF=0 USE_FLAX=0 "
        "OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_PROGRESS_BARS=1 "
        "PYTORCH_ALLOC_CONF=expandable_segments:True python -u " + shlex.join(cmd),
    ]


def ping(rx, tx):
    t = time.perf_counter()
    write(tx, frame("ping"))
    if read(rx, 1) != READY:
        raise ValueError("Invalid echo")
    return elapsed(t)


def one(net, rx, tx, mode, seed, prefix, limit, eos, temperature=1.0):
    cfg = frame({"mode": mode, "prefix": prefix, "seed": seed, "limit": limit})
    times = []
    ids = []
    start = time.perf_counter()
    write(tx, cfg)
    if mode != "server":
        net.begin(prefix)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    if read(rx, 1) != READY:
        raise ValueError("Setup failed")
    setup = elapsed(start)
    decode = time.perf_counter()
    if mode == "server":
        while len(ids) < limit:
            t0 = time.perf_counter()
            last = read_id(read(rx, 3))
            ids.append(last)
            times.append(
                {
                    "up": 0,
                    "down": 3,
                    "matched": 0,
                    "issued": 1,
                    "client": 0.0,
                    "prepare": 0.0,
                    "first": elapsed(t0),
                    "ms": elapsed(t0),
                    "refill": 0,
                    "extra": 0,
                    "weight": 0.0,
                }
            )
            if last in eos:
                break
        expected = ids
    else:
        old = Outcome(0, 0)
        logit = math.log(1.0 / 3.0)
        while len(ids) < limit:
            t0 = time.perf_counter()
            pub, private, _ = seeds(seed, len(times))
            weight = 1.0 / (1.0 + math.exp(-logit))
            msg, xs, qs, score = get_upload(
                mode, net, old, pub, private, weight, temperature
            )
            started = time.perf_counter()
            prep = (started - t0) * 1000
            write(tx, msg)
            h = read(rx, 1)
            reply = h + read(rx, reply_size(mode, h[0]) - 1)
            first = elapsed(started)
            step = {
                "up": len(msg),
                "down": len(reply),
                "prepare": prep,
                "first": first,
                "refill": 0,
                "extra": 0,
                "weight": weight if mode == "adaptive" else 0.0,
            }

            def refill(step=step):
                t = time.perf_counter()
                write(tx, REFILL)
                sz = int.from_bytes(read(rx, 4), "little")
                if sz > 5 * net.vocab + 256:
                    raise ValueError("Oversized dense recovery")
                packet = read(rx, sz)
                step["extra"] = elapsed(t)
                step["refill"] = sz + 5
                p = np.frombuffer(zlib.decompress(packet), dtype="<u4")
                if len(p) != net.vocab or int(p.sum()) != TOTAL:
                    raise ValueError("Corrupt correction vector")
                return p

            old, gradient = finish(mode, xs, qs, score, reply, private, refill, pub)
            if mode == "adaptive":
                logit = float(np.clip(logit - 0.1 * gradient, -30, 30))
            net.commit(old)
            ms = elapsed(t0)
            begin = len(ids)
            for x in old.emitted(xs):
                ids.append(x)
                if x in eos or len(ids) == limit:
                    break
            step.update(
                matched=old.matched,
                issued=len(ids) - begin,
                ms=ms,
                client=ms - first - step["extra"],
            )
            times.append(step)
            if ids[-1] in eos:
                break
        expected = ids[:begin]
    duration = elapsed(decode)
    if mode != "server":
        write(tx, DONE)
    profile = receive(rx)
    if digest(expected) != profile["digest"] or len(expected) != profile["committed"]:
        raise ValueError("Out-of-sync committed prefix")
    if len(times) != len(profile["inference"]):
        raise ValueError("Wrong verifier count")
    for j, rec in enumerate(times):
        rec["verify"] = profile["inference"][j]
        rec["server"] = profile["server"][j]
    if len(profile["extra"]) != sum(t["refill"] > 0 for t in times):
        raise ValueError("Extra exchange mismatch")
    refills = iter(profile["extra"])
    for step in times:
        step["extra_server"] = next(refills) if step["refill"] else 0.0
    return {
        "telemetry": len(frame(profile)),
        "tokens": ids,
        "setup": setup,
        "decode": duration,
        "prefill": profile["prefill"],
        "header": len(cfg) + 1,
        "rounds": times,
        "ended": ids[-1] in eos,
        "seed": seed,
        "digest": digest(ids),
        "verified": len(expected),
    }


def collect(folder, label):
    out = ROOT / "results/live" / label
    out.mkdir(parents=True, exist_ok=True)
    trials, rounds = [], []
    config = json.loads((folder / "plan.json").read_text())
    keys = [e["key"] for e in choose("instruct", config["n"], skip=config["skip"])]
    planned = order(config["modes"], len(keys), config["order_seed"])
    meta = None
    files = sorted(folder.glob("trial-*.json"))
    if len(files) != len(keys) * len(config["modes"]):
        raise ValueError("Cannot collect a partial live panel")
    for index, path in enumerate(files):
        r = json.loads(path.read_text())
        i, j = divmod(index, len(config["modes"]))
        if meta is None:
            meta = r["environment"]
        if (
            r["environment"] != meta
            or r["key"] != keys[i]
            or r["index"] != i
            or r["order"] != j
            or r["mode"] != planned[i][j]
            or r["seed"] != keyed_seed(keys[i], config["seed"])
            or r["digest"] != digest(r["tokens"])
            or r["ended"] != (r["tokens"][-1] in meta["eos"])
            or sum(a["issued"] for a in r["rounds"]) != len(r["tokens"])
            or (not r["ended"] and len(r["tokens"]) != config["horizon"])
        ):
            raise ValueError(f"Inconsistent live trial {path}")
        common = {k: r[k] for k in ("key", "order", "mode", "pair", "index")}
        trials.append(
            {
                **common,
                **{
                    k: r[k]
                    for k in (
                        "header",
                        "telemetry",
                        "seed",
                        "setup",
                        "prefill",
                        "decode",
                        "ended",
                        "digest",
                        "verified",
                        "ping",
                        "prefix_length",
                    )
                },
                "n": len(r["tokens"]),
                "calls": len(r["rounds"]),
            }
        )
        rounds.extend([{**common, "j": j, **row} for j, row in enumerate(r["rounds"])])
    if not trials:
        raise ValueError("No trials")
    for stem, data in [("trials", trials), ("rounds", rounds)]:
        temp = out / (stem + ".partial")
        with temp.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
            w.writeheader()
            for r in data:
                w.writerow(
                    {
                        k: round(v, 6) if isinstance(v, float) else v
                        for k, v in r.items()
                    }
                )
        temp.replace(out / (stem + ".csv"))
    if not (meta["native_grid"] and meta["draft_grid"]):
        print("Reference conversion was used.", flush=True)
    (out / "run.json").write_text(
        json.dumps(
            {"configuration": config, "environment": meta}, indent=2, sort_keys=True
        )
        + "\n"
    )
    print("Saved", out, len(trials), "trials", len(rounds), "rounds", flush=True)


@torch.inference_mode()
def main(args):
    from transformers import AutoTokenizer

    folder = ROOT / "tmp/live" / args.label
    folder.mkdir(parents=True, exist_ok=True)
    if args.collect:
        collect(folder, args.label)
        return
    config = {k: v for k, v in vars(args).items() if k not in ("session", "collect")}
    setup = folder / "plan.json"
    if setup.exists() and json.loads(setup.read_text()) != config:
        raise ValueError("Run settings changed. Use a new label.")
    setup.write_text(json.dumps(config, indent=2) + "\n")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    selected = choose("instruct", args.n, skip=args.skip)
    planned = order(args.modes, len(selected), args.order_seed)
    if len(list(folder.glob("trial-*.json"))) == len(selected) * len(args.modes):
        collect(folder, args.label)
        return
    proc = subprocess.Popen(
        command(args), stdin=subprocess.PIPE, stdout=subprocess.PIPE
    )
    rx, tx = proc.stdout, proc.stdin
    try:
        net = Decoder(model(PAIRS[args.pair][1], False, torch.bfloat16, True))
        tok = AutoTokenizer.from_pretrained(
            MODELS / PAIRS[args.pair][1], local_files_only=True
        )
        meta = receive(rx)
        if (
            meta["pair"] != args.pair
            or meta["vocab"] != net.vocab
            or meta["aligned"] != args.aligned
        ):
            raise ValueError("Inconsistent vocabulary")
        meta.update(
            draft_grid=LIB is not None,
            draft_build=build_info(),
            draft=torch.cuda.get_device_name(),
            draft_torch=torch.__version__,
        )
        eos = set(meta["eos"])
        print("Loaded", meta, flush=True)
        warm = render(tok, "Write one question about the moon.")[0]
        for mode in args.modes:
            trial = one(net, rx, tx, mode, 61223, warm, 8, eos, args.draft_temperature)
            print(
                "Warmup", mode, len(trial["tokens"]), round(trial["decode"]), flush=True
            )
        for i, (row, modes) in enumerate(zip(selected, planned, strict=True)):
            key = row["key"]
            seed = keyed_seed(key, args.seed)
            prefix, _ = render(tok, row["prompt"])
            for j, mode in enumerate(modes):
                file = folder / f"trial-{i:04}-{j:02}.json"
                if file.exists():
                    continue
                rtt = ping(rx, tx)
                result = one(
                    net,
                    rx,
                    tx,
                    mode,
                    seed,
                    prefix,
                    args.horizon,
                    eos,
                    args.draft_temperature,
                )
                result.update(
                    key=key,
                    mode=mode,
                    pair=args.pair,
                    order=j,
                    index=i,
                    prefix_length=len(prefix),
                    ping=rtt,
                    environment=meta,
                )
                temp = file.with_suffix(".partial")
                with temp.open("w") as f:
                    json.dump(result, f, allow_nan=False)
                    f.flush()
                    os.fsync(f.fileno())
                temp.replace(file)
                print(
                    time.strftime("%F %T"),
                    i,
                    j,
                    key,
                    mode,
                    len(result["tokens"]),
                    len(result["rounds"]),
                    round(result["decode"]),
                    round(rtt),
                    flush=True,
                )
        write(tx, frame(None))
    finally:
        tx.close()
        rx.close()
        status = proc.wait()
    if status:
        raise RuntimeError(f"Server exit {status}. Rerun to resume.")
    collect(folder, args.label)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pair", choices=PAIRS)
    p.add_argument("label")
    p.add_argument(
        "--session", help="Colab SSH session. Default is a local child process."
    )
    p.add_argument("--precision", default="fp16", choices=("fp16", "bf16"))
    p.add_argument("--aligned", action="store_true")
    p.add_argument("--nf4", action="store_true")
    p.add_argument("--draft-temperature", type=float, default=1.0)
    p.add_argument("--n", default=32, type=int)
    p.add_argument("--skip", default=192, type=int)
    p.add_argument("--horizon", default=64, type=int)
    p.add_argument("--seed", default=42796, type=int)
    p.add_argument("--order-seed", default=10924, type=int)
    p.add_argument(
        "--modes",
        nargs="+",
        choices=(*METHODS, *EXTRA, "server"),
        default=[*METHODS, "server"],
    )
    p.add_argument("--collect", action="store_true")
    main(p.parse_args())
