"""Exercise the release reader with temporary, explicitly artificial records."""

import json

import pandas as pd
import pytest

from scripts.live_summary import PANELS, RECORDS, study, verify
from src.link import order
from src.prompts import keyed_seed


def fixture(tag, folder):
    pair, skip, temp, modes = PANELS[tag]
    config = {
        "pair": pair,
        "n": 32,
        "aligned": (tag == "aligned"),
        "nf4": (pair == "q14"),
        "precision": "fp16",
        "horizon": 64,
        "seed": 42796,
        "order_seed": 10924,
        "skip": skip,
        "modes": modes.split(),
        "draft_temperature": temp,
        "label": tag,
    }
    info = {
        "configuration": config,
        "environment": dict(config, native_grid=True, draft_grid=True),
    }
    (folder / "run.json").write_text(json.dumps(info))
    trials, rounds = [], []
    for i, names in enumerate(order(config["modes"], 32, 10924)):
        key = f"fixture/{i}"
        for j, mode in enumerate(names):
            common = {"mode": mode, "key": key, "index": i, "order": j, "pair": pair}
            issuer = mode == "server"
            up, down = RECORDS[mode]
            extra = 75 if mode == "interactive" and i == 0 else 0
            trials.append(
                dict(
                    **common,
                    n=1,
                    header=192,
                    telemetry=111,
                    seed=keyed_seed(key, 42796),
                    calls=1,
                    ended=True,
                    verified=int(issuer),
                    digest="a" * 64,
                    setup=2,
                    prefill=1,
                    ping=0.01,
                    decode=5 + extra,
                    prefix_length=22,
                )
            )
            rounds.append(
                dict(
                    **common,
                    j=0,
                    up=up,
                    down=down[-1],
                    refill=extra,
                    matched=0,
                    issued=1,
                    client=0.0 if issuer else 1.0,
                    verify=1,
                    server=1.2,
                    ms=4 + extra,
                    prepare=0.1,
                    extra=extra,
                    extra_server=extra / 2,
                    first=3,
                )
            )
    pd.DataFrame(trials).to_csv(folder / "trials.csv", index=False)
    pd.DataFrame(rounds).to_csv(folder / "rounds.csv", index=False)


@pytest.mark.parametrize("panel", list(PANELS))
def test_complete_and_broken_panel(tmp_path, panel):
    fixture(panel, tmp_path)
    rows, tail, diff, keys = study(panel, tmp_path, b=90)
    assert (
        len(keys) == 32
        and len(tail) == len(PANELS[panel][-1].split())
        and len(diff) > 0
    )
    mic = {(r[1], r[2]): r[3] for r in rows}
    assert mic["shared", "bytes_100"] == 2100
    assert mic["shared", "ttft_request"] == 6
    assert mic["shared", "elapsed_request"] == 7
    if panel == "wan":
        assert mic["interactive", "bytes_100"] == 100 * (118 + 1 + 75 / 32)
        assert mic["interactive", "elapsed_request"] == 7 + 75 / 32
        assert mic["server", "bytes_100"] == 300
    r = pd.read_csv(tmp_path / "rounds.csv")
    r.loc[0, "up"] = 200
    r.to_csv(tmp_path / "rounds.csv", index=False)
    with pytest.raises(ValueError, match="Bad record"):
        verify(panel, tmp_path)
