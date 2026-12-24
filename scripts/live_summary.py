"""Validate complete, paired transport experiments and summarize prompt-level uncertainty.

This analysis is CPU-only. It reads the unrounded order and byte counts, and
elapsed milliseconds stored to six decimal places. Both directions include
the whole application message. Session and diagnostic fields stay separate.
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.analyze import SEED, B, ci
from src.evaluation import DATA
from src.link import order
from src.prompts import keyed_seed

# (pair, first prompt rank, temperature, methods in the randomized schedule)
PANELS = {
    "wan": (
        "q3",
        192,
        1.0,
        "packet small shared sparse interactive head_retry adaptive server",
    ),
    "joint": (
        "q14",
        224,
        1.0,
        "block_hist block block_hist_small sparse_block sparse_block_small shared packet server",
    ),
    "sharp": ("q14", 256, 0.7, "block_hist sparse_block shared packet"),
    "aligned": ("q14", 304, 1.0, "block_hist sparse_block shared server"),
}
# Independently transcribed payloads from the wire specification.
RECORDS = {
    "server": (0, (3,)),
    "shared": (16, (4,)),
    "packet": (32, (4, 64, 96)),
    "small": (32, (4, 29)),
    "adaptive": (32, (4, 64, 96)),
    "sparse": (124, (4,)),
    "sparse_block": (124, (4,)),
    "sparse_block_small": (60, (4,)),
    "block_hist": (16, (112,)),
    "block_hist_small": (16, (47,)),
    "block": (16, (112,)),
    "interactive": (32, (4, 86)),
    "head_retry": (32, (4, 86)),
}


def verify(panel, folder):
    info = json.loads((folder / "run.json").read_text())
    cfg = info["configuration"]
    meta = info["environment"]
    pair, skip, temp, methods = PANELS[panel]
    names = methods.split()
    n = 32
    if (
        cfg["pair"],
        cfg["skip"],
        cfg["draft_temperature"],
        cfg["modes"],
        cfg["label"],
        cfg["n"],
        cfg["horizon"],
        cfg["order_seed"],
        cfg["seed"],
        cfg["aligned"],
    ) != (pair, skip, temp, names, panel, n, 64, 10924, 42796, panel == "aligned"):
        raise ValueError(f"{panel}: configuration differs from plan")
    if (
        meta["aligned"] != cfg["aligned"]
        or meta["pair"] != pair
        or not (meta["draft_grid"] and meta["native_grid"])
        or meta["nf4"] != (pair == "q14")
        or cfg["nf4"] != meta["nf4"]
        or cfg["precision"] != meta["precision"]
        or meta["precision"] != "fp16"
    ):
        raise ValueError("Inconsistent server information")
    t = pd.read_csv(folder / "trials.csv", dtype={"seed": "uint64"})
    r = pd.read_csv(folder / "rounds.csv")
    ident = ["index", "order", "key", "mode", "pair"]
    expected = order(names, n, cfg["order_seed"])
    t = t.sort_values(["index", "order"]).reset_index(drop=True)
    if (
        len(t) != n * len(names)
        or t.key.nunique() != n
        or not np.array_equal(t["index"].values, np.repeat(np.arange(n), len(names)))
        or not np.array_equal(t.order.values, np.tile(np.arange(len(names)), n))
        or not np.array_equal(t["mode"].values, np.ravel(expected))
        or not t.groupby("index").key.nunique().eq(1).all()
        or not t.groupby("index").prefix_length.nunique().eq(1).all()
        or not (t.pair == pair).all()
        or not t.digest.str.fullmatch(r"[a-f0-9]{64}").all()
        or any(
            int(seed) != keyed_seed(k, cfg["seed"])
            for seed, k in zip(t.seed, t.key, strict=True)
        )
        or t.isna().any().any()
        or r.isna().any().any()
        or not t.n.between(1, cfg["horizon"]).all()
        or not ((t.n == cfg["horizon"]) | t.ended).all()
        or not (
            t[["calls", "header", "telemetry", "setup", "decode", "prefill", "ping"]]
            > 0
        )
        .all()
        .all()
        or not (t.groupby(["mode", "order"]).size() == n // len(names)).all()
    ):
        raise ValueError(
            f"{panel}: incomplete pairing, invalid ordering, or wrong trial size"
        )
    r = r.sort_values(["index", "order", "j"]).reset_index(drop=True)
    if (
        not r[ident].equals(
            t.loc[t.index.repeat(t.calls), ident].reset_index(drop=True)
        )
        or not r["j"].eq(r.groupby(ident, sort=False).cumcount()).all()
        or not r.matched.between(0, 4).all()
        or not (r.issued.between(1, 5) & (r.issued <= r.matched + 1)).all()
        or not np.isfinite(r.select_dtypes("number")).all().all()
        or (
            r[
                [
                    "up",
                    "down",
                    "refill",
                    "verify",
                    "server",
                    "extra_server",
                    "first",
                    "extra",
                    "ms",
                    "client",
                    "prepare",
                ]
            ]
            < 0
        )
        .any()
        .any()
        or not (r.server >= r.verify - 1e-5).all()
        or not (r["ms"] >= r["first"] - 1e-5).all()
        or ((r.refill == 0) != (r.extra == 0)).any()
        or ((r.refill == 0) != (r.extra_server == 0)).any()
    ):
        raise ValueError(f"{panel}: incomplete round sequence or invalid timing record")
    for name, s in r.groupby("mode"):
        up, down = RECORDS[name]
        if not (s.up.eq(up) & s.down.isin(down)).all():
            raise ValueError(f"Bad record for {name}")
        if name not in ("interactive", "head_retry") and not s.refill.eq(0).all():
            raise ValueError("Unexpected refill")
        if (
            name in ("interactive", "head_retry")
            and not (
                (s.refill == 0) | ((s.refill >= 5) & (s.down == 86) & (s.matched != 4))
            ).all()
        ):
            raise ValueError("Invalid dense refill")
        if name == "server":
            if not s.matched.eq(0).all():
                raise ValueError("Invalid streaming position")
        elif not np.allclose(
            s["ms"], s["first"] + s.extra + s.client, atol=5e-6, rtol=0
        ):
            raise ValueError("Broken time sum")
    r["rescue"] = r.refill.gt(0).astype(int)
    r["bytes"] = r.up + r.down + r.refill
    r["device"] = r.server + r.extra_server
    r["interactions"] = r["mode"].ne("server").astype(int) + r.rescue
    r["uploaded"] = r.up + r.rescue
    r["downloaded"] = r.down + r.refill - r.rescue
    group = r.groupby(ident, sort=False)
    last = group.tail(1)
    if (r.drop(last.index).eval("issued!=matched+1")).any():
        raise ValueError("Truncation in a nonfinal round")
    agg = group[
        [
            "bytes",
            "uploaded",
            "downloaded",
            "rescue",
            "interactions",
            "verify",
            "device",
            "prepare",
            "client",
            "ms",
            "issued",
            "extra",
            "matched",
        ]
    ].sum()
    agg["first_emit"] = group.ms.first()
    agg["last"] = group.issued.last()
    agg["worst"] = group.bytes.max()
    t = t.join(agg, on=ident, validate="1:1")
    t["done"] = t["mode"].ne("server").astype(int)
    if (
        (t.n != t.issued).any()
        or (t.verified != t.n - t["last"] * t.done).any()
        or (t.decode < t.ms - 0.001).any()
        or (t.n > t.calls * 5).any()
    ):
        raise ValueError("Inconsistent terminal commitment or total time")
    t["bytes"] += t.done
    t["uploaded"] += t.done
    t["exchanges"] = t.calls + t.rescue
    t["elapsed"] = t.setup + t.decode
    t["waiting"] = t.decode - t.client
    t["service"] = t.device + t.client
    return t, r, names


def study(panel, folder, b=B):
    t, r, names = verify(panel, folder)
    n = t["index"].nunique()
    rng = np.random.default_rng(SEED)
    w = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1 / n), size=b)])
    rates = {}
    rows = []
    tails = []
    for name in names:
        s = t[t["mode"] == name].sort_values("index")
        steps = r[r["mode"] == name]
        totals = {
            k: w @ s[k].to_numpy()
            for k in (
                "n",
                "calls",
                "exchanges",
                "rescue",
                "bytes",
                "uploaded",
                "downloaded",
                "interactions",
                "setup",
                "prefill",
                "ping",
                "first_emit",
                "decode",
                "elapsed",
                "device",
                "client",
                "verify",
                "service",
                "header",
                "telemetry",
            )
        }
        per = totals["n"]
        percall = totals["calls"]
        metrics = {
            k + "_100": 100 * totals[k] / per
            for k in (
                "calls",
                "exchanges",
                "rescue",
                "bytes",
                "uploaded",
                "downloaded",
                "interactions",
            )
        }
        metrics.update(
            {
                k + "_ms": totals[k] / per
                for k in ("decode", "elapsed", "device", "client", "verify", "service")
            }
        )
        metrics.update(
            {
                k + "_request": totals[k] / n
                for k in (
                    "header",
                    "telemetry",
                    "setup",
                    "prefill",
                    "ping",
                    "first_emit",
                    "bytes",
                )
            }
        )
        metrics.update(
            {k + "_call": totals[k] / percall for k in ("device", "client", "verify")}
        )
        metrics["tokens_s"] = 1000 * per / totals["decode"]
        metrics["ttft_request"] = (totals["setup"] + totals["first_emit"]) / n
        metrics["elapsed_request"] = totals["elapsed"] / n
        metrics["bytes_round"] = (totals["bytes"] - (name != "server") * n) / percall
        metrics["rescue_rate"] = totals["rescue"] / percall
        metrics["requests_rescued"] = w @ s.rescue.gt(0).astype(float).to_numpy() / n
        rates[name] = metrics
        tails.append(
            {
                "panel": panel,
                "mode": name,
                "trials": n,
                "tokens": int(s.n.sum()),
                "calls": int(s.calls.sum()),
                "refills": int(s.rescue.sum()),
                "ended": int(s.ended.sum()),
                "request_max": int(s.worst.max()),
                "round_p95": float(steps.bytes.quantile(0.95, interpolation="higher")),
                "round_p99": float(steps.bytes.quantile(0.99, interpolation="higher")),
                "trial_bytes_max": int(s.bytes.max()),
                "p50_ms_token": float((s.decode / s.n).median()),
                "p95_ms_token": float((s.decode / s.n).quantile(0.95)),
                "p95_bytes_token": float((s.bytes / s.n).quantile(0.95)),
                "p50_ping": float(s.ping.median()),
                "p95_ping": float(s.ping.quantile(0.95)),
                "p95_ms_round": float(steps.ms.quantile(0.95)),
                "max_ms_round": float(steps.ms.max()),
                "max_refills": int(s.rescue.max()),
            }
        )
    diffs = []
    for name, metrics in rates.items():
        if "server" in rates and name != "server":
            ref = rates["server"]
            metrics["break_even_ms"] = (
                (ref["device_ms"] - metrics["service_ms"])
                * 100
                / metrics["interactions_100"]
            )
            metrics["device_saved"] = 100 * (
                1 - metrics["device_ms"] / ref["device_ms"]
            )
            metrics["decode_saved"] = 100 * (
                1 - metrics["decode_ms"] / ref["decode_ms"]
            )
            metrics["verify_saved"] = 100 * (
                1 - metrics["verify_ms"] / ref["verify_ms"]
            )
        rows.extend([[panel, name, k, *ci(val)] for k, val in metrics.items()])
    for name, other in combinations(names, 2):
        for k in sorted(set(rates[name]) & set(rates[other])):
            diffs.append([panel, name, other, k, *ci(rates[other][k] - rates[name][k])])
    return rows, tails, diffs, set(t.key)


def caches(root):
    out = []
    keys = None
    for pair in ("q3", "q14"):
        for aligned in (False, True):
            data = pd.read_csv(root / (pair + ("-aligned" if aligned else "") + ".csv"))
            distinct = set(data.key)
            if keys is None:
                keys = distinct
            plan = (0, 4, 2, 3, 1, 4, 0, 3, 2, 1)
            if (
                keys != distinct
                or len(keys) != 16
                or len(data) != 16 * 60
                or data.duplicated(["key", "t", "kind"]).any()
                or data.isna().any().any()
                or set(data.kind) != {"shape", "suffix"}
                or not data.tv.between(0, 1).all()
                or not (data.max(axis=0, numeric_only=True)["tv"] <= 1)
                or not (
                    (data.pair == pair)
                    & (data.aligned == aligned)
                    & (data.skip == 288)
                    & (data.nf4 == (pair == "q14"))
                    & (data.seed == 4192)
                    & (data.precision == "fp16")
                ).all()
                or not np.array_equal(
                    data["matched"].to_numpy(), np.take(plan, data.call)
                )
                or not (data.bitwise_same.eq(1) == data.tv.eq(0)).all()
                or not (
                    data.groupby(["key", "kind"]).t.apply(
                        lambda q: sorted(q) == list(range(30))
                    )
                ).all()
                or not (data.groupby("key").digest.nunique() == 1).all()
            ):
                raise ValueError(f"Incomplete numerical audit {pair}, {aligned}")
            for kind, g in data.groupby("kind"):
                out.append(
                    {
                        "pair": pair,
                        "aligned": aligned,
                        "kind": kind,
                        "rows": len(g),
                        "identical": int(g.bitwise_same.sum()),
                        "mean_tv": g.tv.mean(),
                        "max_tv": g.tv.max(),
                        "max_abs": g["max"].max(),
                        "lead_changes": int(g.leading_flip.sum()),
                        "draw_changes": int(g.same_coin_change.sum()),
                    }
                )
    return pd.DataFrame(out), keys


def main(args):
    rows, tails, diffs = [], [], []
    keys = set()
    for panel in args.panels or PANELS:
        m, t, c, test = study(panel, args.root / "live" / panel, args.boot)
        rows += m
        tails += t
        diffs += c
        if keys & test:
            raise ValueError("Live prompt overlap")
        keys.update(test)
    args.out.mkdir(parents=True, exist_ok=True)
    common = ["metric", "estimate", "lo", "hi"]
    for filename, df in [
        ("live", pd.DataFrame(rows, columns=["panel", "mode", *common])),
        ("tails", pd.DataFrame(tails)),
        (
            "live_contrasts",
            pd.DataFrame(diffs, columns=["panel", "base", "alternative", *common]),
        ),
    ]:
        df.to_csv(args.out / (filename + ".csv"), index=False, float_format="%.9f")
        if filename == "live":
            print(
                df.pivot(index=["panel", "mode"], columns="metric", values="estimate")
                .reindex(
                    columns=[
                        "calls_100",
                        "bytes_round",
                        "device_ms",
                        "decode_ms",
                        "tokens_s",
                        "device_saved",
                        "break_even_ms",
                    ]
                )
                .round(3)
                .to_string()
            )
    if not args.skip_cache:
        results, audit = caches(args.root / "cache")
        if keys & audit:
            raise ValueError("Numerical and live prompt overlap")
        results.to_csv(args.out / "cache.csv", index=False, float_format="%.14g")
        print(results.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=DATA / "tables")
    parser.add_argument("--boot", type=int, default=B)
    parser.add_argument("--skip-cache", action="store_true")
    parser.add_argument("panels", nargs="*")
    main(parser.parse_args())
