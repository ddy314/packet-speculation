"""Replay adaptive controllers conditional on actual target continuations."""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
import zstandard as zstd

from src.feedback import observation, update_signal
from src.prompts import ROOT, keyed_seed
from src.renewal import choose_heads, padded, schedule
from src.value import value

WIDTHS = (8, 4)
L = 4


def baseline(df):
    keys, lengths, s = padded(df)
    diags = schedule(s, WIDTHS) + [s["gumbel"]]
    ref, stay, spend = value(diags, s["time"], lengths, L)
    heads = choose_heads(
        [np.ones_like(s["tv"])] + [s[f"tail{h}"] for h in range(1, max(WIDTHS))], WIDTHS
    )
    return (
        {k: i for i, k in enumerate(keys)},
        ref,
        stay,
        spend,
        np.stack(diags),
        s["time"],
        np.stack(heads + [np.zeros_like(heads[0])]),
    )


def steps(path, rows, v, dtype):
    with (
        path.with_suffix(".zst").open("rb") as f,
        zstd.ZstdDecompressor().stream_reader(f) as reader,
    ):
        for t in range(max(r["n"] for r in rows)):
            live = [i for i, r in enumerate(rows) if t < r["n"]]
            n = len(live) * 2 * v * 2
            buf = bytearray(n)
            if reader.readinto(buf) != n:
                raise OSError("Incomplete cache")
            yield t, live, torch.frombuffer(buf, dtype=dtype).view(len(live), 2, v)
        if reader.read(1):
            raise OSError("Extra cache data")


@torch.inference_mode()
def replay(path, base, policies, args, lanes, state):
    meta = json.loads(path.read_text())
    rows = meta["records"]
    keys, ref, stay, spend, D, W, H = base
    b = len(rows)
    k = len(policies)
    ids = np.array([keys[r["key"]] for r in rows])
    seed = keyed_seed(path.stem, args.seed)
    rng = torch.Generator(device=args.device).manual_seed(seed)
    logit = state[:, lanes].copy()
    slot = np.zeros((k, b), dtype=int)
    used = np.zeros_like(slot)
    calls = np.zeros_like(slot)
    total = np.zeros_like(logit)
    rewards = np.zeros_like(logit)
    miss = np.zeros_like(logit)
    nvisit = np.zeros_like(logit)
    average = np.zeros_like(logit)
    loss = np.zeros_like(logit)
    trends = np.zeros((k, b, 4))
    moments = np.zeros((k, b, 4))
    rates = np.array([v for _, v in policies])[:, None]
    t0 = time.monotonic()
    for t, ix, raw in steps(path, rows, meta["vocab"], torch.bfloat16):
        u = used[:, ix]
        j = slot[:, ix]
        g = ids[ix]
        tok = np.array([rows[i]["tokens"][t] for i in ix])
        logp = raw.to(device=args.device, dtype=torch.float64)
        p, r0 = [torch.softmax(logp[:, a], -1) for a in (0, 1)]
        r1 = r0.square()
        r1 = r1 / r1.sum(-1, keepdim=True)
        weight = 1.0 / (1.0 + np.exp(-logit[:, ix]))
        h = H[u, g, t]
        m = np.array([*WIDTHS, 0])[u] - h

        def expand(x):
            return x[None].expand(k, *x.shape)

        def tensor(x):
            return torch.as_tensor(x, device=args.device)

        y = expand(tensor(tok))
        coins = torch.rand(
            (5, len(ix)), device=args.device, dtype=torch.float64, generator=rng
        )[:, None, :]
        noise = torch.empty_like(p).exponential_(generator=rng)
        noise.scatter_(1, y[0, :, None], 0.0)
        p, r0, r1 = expand(p), expand(r0), expand(r1)
        q = torch.lerp(r0, r1, tensor(weight)[..., None])
        x, hit, keep, safe, tv = observation(
            p, q, y, tensor(h), tensor(m), coins, noise[None]
        )
        signal = torch.stack(
            [
                update_signal(mode, p[l], q[l], r0[l], r1[l], x[l], y[l], args.gamma)
                for l, (mode, rate) in enumerate(policies)
            ]
        )
        arr = torch.stack([x, hit, keep, safe, tv, signal]).cpu().numpy()
        if not np.isfinite(arr).all():
            raise ValueError("Nonfinite conditional draw")
        observed = arr[0].astype(int)
        d, w = arr[1:3]
        kept = arr[3].astype(bool)
        delta, sg = arr[4:]
        visit = j < L
        equal = observed == tok
        if np.any(kept & ~equal):
            raise AssertionError("Bad free continuation")
        calls[:, ix] += j == 0
        nvisit[:, ix] += visit
        loss[:, ix] += visit * delta
        miss[:, ix] += visit & ~equal
        average[:, ix] += weight * visit
        bucket = min(t // 32, 3)
        trends[:, ix, bucket] += weight * visit
        moments[:, ix, bucket] += visit
        # The expected baseline continuation cost difference is an unbiased
        # control variate. Direct counts are retained for every trajectory.
        a = spend[u, j.clip(max=L - 1), g, t]
        z = stay[u, j.clip(max=L - 1), g, t]
        rewards[:, ix] += visit * ((d - D[u, g, t]) * a + (w - W[g, t]) * (z - a))
        grads = total[:, ix] + sg * visit
        finish = visit & ((~equal) | (j == L - 1))
        logit[:, ix] = np.clip(logit[:, ix] - rates * finish * grads, -30, 30)
        total[:, ix] = np.where(finish, 0.0, grads)
        used[:, ix] = np.where(visit & equal, np.minimum(u + (~kept), len(WIDTHS)), 0)
        slot[:, ix] = np.where(visit & equal, j + 1, 0)
    state[:, lanes] = logit
    records = []
    for l, (mode, eta) in enumerate(policies):
        for i, row in enumerate(rows):
            stat = {
                "lane": int(lanes[i]),
                "key": row["key"],
                "mode": mode,
                "eta": eta,
                "n": row["n"],
                "seed": args.seed,
                "calls": calls[l, i],
                "ref": ref[ids[i]],
                "adv": rewards[l, i],
                "visits": nvisit[l, i],
                "errors": miss[l, i],
                "tv_sum": loss[l, i],
                "weight": average[l, i] / nvisit[l, i],
            }
            for j in range(4):
                stat[f"weight{j}"] = (
                    trends[l, i, j] / moments[l, i, j] if moments[l, i, j] else np.nan
                )
            records.append(stat)
    print(path.stem, len(rows), round(time.monotonic() - t0, 2), flush=True)
    return records


def main(args):
    policies = [(m, float(h)) for m, h in (p.split("=") for p in args.policies)]
    base = baseline(
        pd.read_parquet(ROOT / "results" / args.label / (args.pair + ".parquet"))
    )
    dest = ROOT / "results/adapt" / args.label
    dest.mkdir(parents=True, exist_ok=True)
    cache = ROOT / "tmp/feedback" / args.label / args.pair / f"{args.name}-{args.seed}"
    cache.mkdir(parents=True, exist_ok=True)
    allparts = []
    files = sorted((ROOT / "tmp/paths" / args.label / args.pair).glob("batch-*.json"))
    shuffle = np.random.default_rng(7831)
    shuffle.shuffle(files)
    lane_count = args.lanes if args.lanes else len(base[0])
    state = np.full(
        (len(policies), lane_count), np.log(args.start / (1.0 - args.start))
    )
    offset = 0
    for path in files:
        b = len(json.loads(path.read_text())["records"])
        if b > lane_count:
            raise ValueError("Too few lanes for this batch")
        lanes = shuffle.permutation(np.arange(offset, offset + b) % lane_count)
        offset += b
        file = cache / (path.stem + ".json")
        if file.exists():
            chunk = json.loads(file.read_text())
            if chunk["config"] != vars(args):
                raise ValueError("Arguments changed, choose a new name")
            state[:, lanes] = np.asarray(chunk["next"])
            allparts.extend(chunk["results"])
        else:
            result = replay(path, base, policies, args, lanes, state)
            partial = file.with_suffix(".part")
            partial.write_text(
                json.dumps(
                    {
                        "config": vars(args),
                        "results": result,
                        "next": state[:, lanes].tolist(),
                    },
                    default=float,
                )
            )
            partial.replace(file)
            allparts.extend(result)
    df = pd.DataFrame(allparts)
    if len(df) != len(base[0]) * len(policies):
        raise ValueError("Missing trajectories")
    target = dest / f"{args.pair}-{args.name}-{args.seed}.csv"
    df.to_csv(target, index=False, float_format="%.10f")
    print(target, len(df))
    print(df.groupby(["mode", "eta"])[["adv", "weight", "weight3"]].mean().round(4))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pair")
    parser.add_argument("label")
    parser.add_argument("policies", nargs="+")
    parser.add_argument("--start", type=float, default=0.5)
    parser.add_argument("--gamma", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=3117)
    parser.add_argument("--name", default="primary")
    parser.add_argument("--lanes", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    main(parser.parse_args())
