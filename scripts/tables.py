"""Generate all tabular cells from checked estimates. No model execution."""

from __future__ import annotations

import argparse
import functools
import json
import operator
from pathlib import Path

import numpy as np

from scripts.report import (
    CODES,
    DATA,
    FULL,
    GRID,
    JOINT,
    LIVE_METHODS,
    LIVE_NAMES,
    MARKS,
    NARROW,
    PAPER,
    PRIMARY,
    SHARED,
    SPARSE,
    SUMMARY,
    TOKEN,
    TUNED,
    Data,
)


def f(x, n=2):
    if not np.isfinite(x):
        raise ValueError("Nonfinite table entry")
    s = f"{x:.{n}f}"
    return "$-" + s[1:] + "$" if s.startswith("-") else s


def ci(r, n=2):
    return f"[{f(r.lo, n)}, {f(r.hi, n)}]"


def bold(s):
    return r"\textbf{" + s + "}"


def make_table(out, name, headers, rows, *, spec=None):
    cols = spec or "l" + "r" * (len(headers) - 1)
    a = [
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}" + cols + r"@{}}",
        r"\toprule",
        " & ".join(headers) + r"\\",
        r"\midrule",
    ]
    for row in rows:
        if row is None:
            a.append(r"\midrule")
        else:
            if len(row) != len(headers):
                raise ValueError(f"{name}: unexpected number of cells")
            a.append(" & ".join(str(x) for x in row) + r"\\")
    a += [r"\bottomrule", r"\end{tabular*}"]
    (out / (name + ".tex")).write_text("\n".join(a) + "\n")


def main_panel(d, out):
    tags = {
        "q25": "Qwen2.5 0.5 / 1.5",
        "q3": "Qwen3 0.6 / 1.7",
        "q8": "Qwen3 0.6 / 8",
        "olmo": "OLMo 2 1 / 7",
        "smol": "SmolLM2 0.135 / 1.7",
        "pool": bold("Pooled primary"),
    }
    rows, cal, small, shifts, tuning = [], [], [], [], []
    counts = {p: int(d.prompts(p).n.sum()) for p in d.pairs}
    counts["pool"] = sum(counts[p] for p in PRIMARY)
    for p in (*PRIMARY, "pool", *d.pairs[4:]):
        if p in ("pool", "olmo"):
            for arr in [rows, cal, small]:
                arr.append(None)
        code = bold("Pool") if p == "pool" else CODES[p]
        block = [
            f(d.rate(p, k)) for k in (SHARED, TOKEN, "full", MARKS, JOINT, FULL, SPARSE)
        ]
        removed = (d.rate(p, SHARED) - d.rate(p, JOINT)) / (
            d.rate(p, SHARED) - d.rate(p, FULL)
        )
        rows.append([code, tags[p], f"{counts[p]:,}", *block, f(100 * removed, 1)])
        diff = d.delta(p, TUNED, GRID)
        cal.append(
            [
                code,
                f(d.rate(p, "tuned_gumbel")),
                f(d.rate(p, GRID)),
                f(d.rate(p, TUNED)),
                f(diff.estimate, 3),
                ci(diff, 3),
            ]
        )
        small.append(
            [
                code,
                *[
                    f(d.rate(p, k))
                    for k in (
                        "small",
                        "count_small",
                        NARROW,
                        "joint_rk64_6_100",
                        "tuned_small",
                        "tuned_narrow",
                        "tuned_joint_all64",
                    )
                ],
            ]
        )
        if p != "pool":
            raw = d.rate(p, "full")
            row = [code] + [
                f(raw - d.rate(p, k), 3) for k in ("hard", "mass", "shape", "temp70")
            ]
            shifts.append(row)
            vals = []
            for task in ("code", "gsm", "chat", "multi"):
                a = d.tuning.at[("main", p, TUNED, task), "choice"].split("_")[-1]
                b = d.tuning.at[("main", p, GRID, task), "choice"].split("_")[-2:]
                vals += [f"{int(a) / 100:.2f}", f"{b[0]} / {int(b[1]) / 100:.2f}"]
            tuning.append([code, *vals])
    make_table(
        out,
        "models",
        [
            "Pair",
            "Draft / target (B)",
            "Tokens",
            "Shared",
            "Token",
            "Max.",
            "Marks",
            "Counts",
            "Full",
            "Sparse",
            r"Gap (\%)",
        ],
        rows,
        spec="llrrrrrrrrr",
    )
    make_table(
        out,
        "tuned",
        ["Pair", "Shared", "Sparse", "Counts", "Gain", "95\\% interval"],
        cal,
    )
    make_table(
        out,
        "small",
        ["Pair", "Token", "T-count", "Block", "Sparse", "T-cal.", "B-cal.", "S-cal."],
        small,
    )
    make_table(
        out, "interventions", ["Pair", "Top six", "Mass", "Shape", "Both"], shifts
    )
    header = ["Pair"] + functools.reduce(
        operator.iadd,
        ([name, "Sparse"] for name in ("Code", "Math", "Chat", "Aya")),
        [],
    )
    make_table(out, "selection", header, tuning)
    print("Path counts", counts)


def mechanisms(d, out):
    r = []
    for title, key in [
        ("Independent draws", "independent"),
        ("Point draft", "top1"),
        ("Three target entries", "known3"),
        ("Shared race", SHARED),
        ("Balanced list", "balanced"),
        ("Quantized lattice", "qsv128"),
        ("Sparse token", "packed128_11"),
        (None, None),
        ("Token packet", TOKEN),
        ("No head entries", "no_head"),
        ("Independent test", "independent_coin"),
        ("First two slots", "first_slots"),
        ("Count replacement", "count"),
        ("Full token test", "full"),
        (None, None),
        ("Sparse block", SPARSE),
        ("Block with marks", MARKS),
        ("Block with counts", JOINT),
        ("Full block", FULL),
    ]:
        if key is None:
            r.append(None)
            continue
        rate = d.pooled.loc[key]
        r.append([title, f(rate.estimate, 3), ci(rate, 3)])
    make_table(out, "mechanisms", ["Verifier", "Calls", "95\\% interval"], r)
    r = []
    for l in (1, 2, 3, 4, 5, 6, 8, 12):
        cols = (
            [f"depth{l}_{k}" for k in ("gumbel", "packet", "full", "joint")]
            if l != 4
            else [SHARED, TOKEN, "full", FULL]
        )
        r.append([l, *[f(d.rate("pool", k)) for k in cols]])
    make_table(out, "lengths", ["Proposals", "Shared", "Token", "Max.", "Full"], r)
    r = []
    for p in d.pairs:
        r.append(
            [
                CODES[p],
                *[
                    f(d.diagnostic(p, k), 3)
                    for k in ("bias1", "bias12", "refills", "extra")
                ],
            ]
        )
    make_table(out, "retries", ["Pair", "Bias 1", "Bias 12", "Dense", "Repeat"], r)
    r = []
    for name, group in [
        ("Code", "code"),
        ("Math", "gsm"),
        ("Chat", "chat"),
        ("Aya", "multi"),
        (None, None),
        ("Low entropy", "bottom_entropy_quartile"),
        ("High entropy", "top_entropy_quartile"),
        ("Natural stop", "ended"),
        ("Length cap", "not_ended"),
        ("Full prompt", "untrimmed"),
        ("Low repetition", "low_repetition"),
    ]:
        if group is None:
            r.append(None)
            continue
        values = []
        for key in (SHARED, JOINT, FULL, SPARSE):
            tmp = [d.slices.loc[("main", p, group, key)] for p in PRIMARY]
            n = sum(x.tokens for x in tmp)
            values.append(f(sum(x.tokens * x.estimate for x in tmp) / n))
        r.append([name, f"{n:,.0f}", *values])
    make_table(
        out, "slices", ["Group", "Tokens", "Shared", "Counts", "Full", "Sparse"], r
    )
    r = []
    for p in PRIMARY:
        row = [CODES[p]]
        for k in ["fixed", "output", "reject", "sign", "centered", "teacher"]:
            v = d.feedback.loc[(p, k, "calls_saved")]
            row.append(f(v.estimate, 3))
        r.append(row)
    make_table(
        out,
        "learn",
        ["Pair", "Fixed", "Log loss", "Reject", "Sign", "Centered", "Oracle"],
        r,
    )
    r = []
    for p in PRIMARY:
        row = [CODES[p]]
        for k in ["centered", "sign"]:
            c = d.feedback.loc[(p, k, "calls_saved")]
            z = d.feedback.loc[(p, k, "direct_saved")]
            row += [ci(c, 3), f(z.estimate, 3)]
        r.append(row)
    make_table(out, "learner_ci", ["Pair", "Centered CI", "Raw", "Sign CI", "Raw"], r)


def transfer(d, out):
    if not d.stress:
        return
    r = []
    for lab in d.stress:
        gap = d.delta("q3", TUNED, GRID, lab)
        name = {
            "stress-base": "Base",
            "stress-seed": "New seed",
            "stress-hot": "Hot",
            "stress-top": "Top-$k,p$",
        }[lab]
        row = (
            [name, f"{int(d.prompts('q3', lab).n.sum()):,}"]
            + [
                f(d.rate("q3", k, lab))
                for k in (SHARED, SPARSE, JOINT, FULL, GRID, TUNED)
            ]
            + [f(gap.estimate, 3), ci(gap, 3)]
        )
        r.append(row)
    make_table(
        out,
        "transfer",
        [
            "Target",
            "Tokens",
            "Shared",
            "Sparse",
            "Counts",
            "Full",
            "S-cal.",
            "C-cal.",
            "Gain",
            r"95\% interval",
        ],
        r,
    )


def wire(d, out):
    r = []
    for file in ["wire", "joint"]:
        checks = json.loads((DATA / "audit" / (file + ".json")).read_text())["checks"]
        for k, v in checks.items():
            name = {
                "count": "Token counts",
                "marked": "Token marks",
                "feedback": "Feedback",
                "joint_count": "Block counts",
                "joint_marked": "Block marks",
            }[k]
            r.append(
                [
                    name,
                    v["max_payload"],
                    f(v["empirical_tv"], 4),
                    f(v["max_standardized_cell"], 2),
                    f(v["calls"], 4),
                    f(v["calls_z"], 2) if "calls_z" in v else "---",
                ]
            )
    make_table(out, "wire", ["Rule", "B", "TV", r"Max $|z|$", "Calls", r"$z$"], r)
    if not hasattr(d, "cache"):
        return
    r = []
    p = "q3"
    for aligned in (False, True):
        for kind in ("suffix", "shape"):
            result = d.cache.loc[(p, aligned, kind)]
            r.append(
                [
                    CODES[p],
                    "Fixed" if aligned else "Standard",
                    "Tail" if kind == "suffix" else "Step",
                    f"{int(result.identical)}/{int(result.rows)}",
                    f(result.mean_tv, 5),
                    f(result.max_tv, 5),
                    int(result.lead_changes),
                    int(result.draw_changes),
                ]
            )
    make_table(
        out,
        "cache",
        ["Pair", "Layout", "Check", "Identical", "Mean TV", "Max TV", "Lead", "Draw"],
        r,
        spec="lllrrrrr",
    )


def live(d, out):
    if not d.panels:
        return
    r = []
    for panel in d.panels:
        if r:
            r.append(None)
        for j, mode in enumerate(d.modes(panel)):
            row = d.tails.loc[(panel, mode)]

            def met(key, panel=panel, mode=mode):
                return d.field(panel, mode, key)

            r.append(
                [
                    LIVE_NAMES[panel] if j == 0 else "",
                    LIVE_METHODS[mode],
                    int(row.tokens),
                    int(row.calls),
                    int(row.refills),
                    f(met("bytes_round"), 1),
                    f"{row.request_max:,.0f}",
                    f(met("device_ms"), 1),
                    f(met("client_ms"), 1),
                    f(met("decode_ms"), 1),
                    f(row.p95_ms_token, 1),
                    f(met("tokens_s"), 2),
                ]
            )
    make_table(
        out,
        "live",
        [
            "Study",
            "Method",
            "Tokens",
            "Calls",
            "Extra",
            "B/call",
            "Max B",
            "Server",
            "Client",
            "Time",
            "P95",
            "Tok/s",
        ],
        r,
        spec="llrrrrrrrrrr",
    )
    r = []
    for panel in d.panels:
        mode = "packet" if panel == "wan" else "block_hist"
        if "server" not in d.modes(panel):
            continue
        shown = (
            (mode, "server")
            if panel == "wan"
            else (mode, "sparse_block", "shared", "server")
        )
        if r:
            r.append(None)
        for name in shown:

            def val(metric, panel=panel, name=name):
                return d.live.loc[(panel, name, metric)]

            tm = val("decode_ms")
            se = val("device_ms")
            r.append(
                [
                    LIVE_NAMES[panel],
                    LIVE_METHODS[name],
                    f(se.estimate, 1),
                    ci(se, 1),
                    f(tm.estimate, 1),
                    ci(tm, 1),
                    f(val("ttft_request").estimate, 0),
                    f(val("elapsed_request").estimate / 1000, 2),
                    f(val("break_even_ms").estimate, 1) if name != "server" else "---",
                ]
            )
    make_table(
        out,
        "link",
        [
            "Study",
            "Method",
            "Server",
            "95\\% interval",
            "Time",
            "95\\% interval",
            "First (ms)",
            "Total (s)",
            r"$R^*$",
        ],
        r,
        spec="llrrrrrrr",
    )


def main(d, out):
    out.mkdir(exist_ok=True, parents=True)
    main_panel(d, out)
    mechanisms(d, out)
    wire(d, out)
    transfer(d, out)
    live(d, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=SUMMARY)
    p.add_argument("--out", type=Path, default=PAPER / "tables")
    p.add_argument("--partial", action="store_true")
    a = p.parse_args()
    main(Data(a.data, a.partial), a.out)
