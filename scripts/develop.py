"""Screen fixed budget allocations on MBPP and UltraFeedback development paths only."""

from itertools import product

import pandas as pd

from src.packing import cost
from src.prompts import ROOT
from src.renewal import padded, renew, schedule


def schedules(cap):
    for r in range(1, 5):
        for widths in product(range(1, 14), repeat=r):
            if widths != tuple(sorted(widths, reverse=True)):
                continue
            if cost(4, widths) <= cap < cost(4, widths) + 7:
                yield widths


def development():
    records = []
    for pair in ("q25", "smol"):
        df = pd.read_parquet(ROOT / "results/pilot" / (pair + ".parquet"))
        _, n, s = padded(df)

        def calls(d, n=n, s=s):
            return (
                renew(d, n, 4, base=s["gumbel"], keep=s["time"])[0].sum()
                / n.sum()
                * 100
            )

        b, m = calls(s["gumbel"]), calls(s["full"])
        for cap in (64, 128):
            for widths in schedules(cap):
                c = calls(schedule(s, widths))
                records.append(
                    [
                        pair,
                        cap,
                        "packet",
                        "+".join(map(str, widths)),
                        c,
                        (b - c) / (b - m),
                    ]
                )
            for name, x in s.items():
                if name.startswith(f"packed{cap}_") or name == f"qsv{cap}":
                    c = calls(x)
                    records.append([pair, cap, "sparse", name, c, (b - c) / (b - m)])
    frame = pd.DataFrame(
        records, columns=["pair", "cap", "kind", "schedule", "calls", "gain"]
    )
    frame.to_csv(ROOT / "results/pilot/selection.csv", index=False, float_format="%.9f")
    out = (
        frame.groupby(["cap", "kind", "schedule"])[["calls", "gain"]]
        .mean()
        .sort_values("calls")
    )
    print(
        out.groupby(level=[0, 1])
        .head(4)
        .sort_index(level=[0, 1], sort_remaining=False)
        .round(6)
    )


if __name__ == "__main__":
    development()
