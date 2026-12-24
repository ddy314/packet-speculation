import socket
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from cloud.service import serve
from scripts.live import one, order, ping
from src.engine import Decoder
from src.exchange import EXTRA, METHODS
from src.link import frame, receive, write
from src.protocol import Outcome


def tiny(seed):
    torch.manual_seed(seed)
    cfg = Qwen3Config(
        vocab_size=128,
        hidden_size=32,
        head_dim=8,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        tie_word_embeddings=False,
        attention_dropout=0.0,
        use_sliding_window=False,
    )
    return Decoder(Qwen3ForCausalLM(cfg).eval())


@torch.inference_mode()
def test_cache_rollback_matches_full_forward():
    for draft in [False, True]:
        net = tiny(733)
        prefix = [3, 100, 34]
        net.begin(prefix)
        for matched in [0, 1, 2, 3, 4, 4, 0, 4]:
            xs = [29, 53, 108, 11]
            if draft:

                def select(p, t, xs=xs):
                    return xs[t], p

                _, prob = net.draft(len(xs), select)
            else:
                prob = net.probabilities(xs)
            reference = net.net(
                input_ids=torch.tensor([prefix + xs]), use_cache=False
            ).logits
            reference = torch.softmax(reference.double(), -1)[
                0, len(prefix) - 1 :
            ].numpy()
            np.testing.assert_allclose(
                prob, reference[: len(prob)], rtol=1e-6, atol=1e-8
            )
            outcome = Outcome(matched, 65)
            net.commit(outcome)
            prefix.extend(outcome.emitted(xs))
            assert net.committed == len(prefix)


def test_balanced_order():
    modes = [*METHODS, "server"]
    orders = np.array(order(modes, 32, 1042))
    for j in range(orders.shape[1]):
        assert all((orders[:, j] == mode).sum() == 4 for mode in modes)
    assert all(set(row) == set(modes) for row in orders)


@torch.inference_mode()
def test_stream_and_rollback():
    net, draft = tiny(401), tiny(711)
    with ThreadPoolExecutor(max_workers=1) as pool:
        a, b = socket.socketpair()
        with a, b, a.makefile("rwb") as c, b.makefile("rwb") as s:
            a.settimeout(25)
            b.settimeout(25)
            future = pool.submit(serve, net, s, s, set(), {})
            assert receive(c)["vocab"] == 128
            assert ping(c, c) >= 0
            count = 0
            for mode in (*METHODS, *EXTRA, "server"):
                limit = 192 if mode in ("interactive", "head_retry") else 49
                r = one(draft, c, c, mode, 21435, [12, 34, 111, 22], limit, set())
                assert len(r["tokens"]) == limit
                assert sum(x["issued"] for x in r["rounds"]) == limit
                assert limit - 5 <= r["verified"] <= limit
                if mode == "server":
                    assert len(r["rounds"]) == limit
                for item in r["rounds"]:
                    assert 0 <= item["matched"] <= 4
                    if mode in ("packet", "small", "adaptive", "shared", "sparse"):
                        assert item["up"] + item["down"] <= 128
                    if item["refill"]:
                        assert mode in ("interactive", "head_retry")
                        count += 1
            write(c, frame(None))
            assert count > 0
            future.result(timeout=10)


@torch.inference_mode()
def test_paired_shapes_and_rolled_back_rows():
    from scripts.cache_audit import PLAN, trial

    results, path = trial(tiny(849).net, [5, 9, 85, 7, 12], seed=1901)
    assert len(results) == 2 * (len(PLAN) + sum(PLAN))
    assert len(path) == len(PLAN) + sum(PLAN) + 4
    assert all(r["tv"] < 5e-7 for r in results)
    assert all(r["bitwise_same"] for r in results if r["kind"] == "suffix")


@torch.inference_mode()
def test_physical_slot_agrees_with_causal_reference():
    from scripts.cache_audit import trial
    from src.aligned import AlignedDecoder

    for seed in range(4):
        target = tiny(1151 + seed).net
        aligned = AlignedDecoder(target)
        prefix = [12, 18, 4, 7][: seed + 1]
        aligned.begin(prefix)
        for k in (2, 3, 4, 0, 1, 1, 4):
            xs = [15, 16, 17, 18]
            pred = aligned.probabilities(xs)
            gold = torch.softmax(
                target(
                    input_ids=torch.tensor([prefix + xs]), use_cache=False
                ).logits.double(),
                -1,
            )[0, len(prefix) - 1 :].numpy()
            np.testing.assert_allclose(pred, gold, atol=1e-8, rtol=1e-6)
            aligned.commit(Outcome(k, 61))
            prefix.extend(xs[:k] + [61])
        data, _ = trial(target, prefix, 1123 + seed, aligned=True)
        assert all(row["bitwise_same"] for row in data)
