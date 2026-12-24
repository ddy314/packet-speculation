from itertools import combinations

import numpy as np

from src.packing import (
    decode_sparse,
    encode_sparse,
    sparse_options,
    subset_index,
    subset_inverse,
)


def test_combinadic():
    for n in range(3, 11):
        for h in range(1, n + 1):
            for s in combinations(range(n), h):
                assert subset_inverse(n, h, subset_index(s)) == list(s)


def test_sparse_roundtrip():
    gen = np.random.default_rng(85323)
    for v in (49152, 151936):
        for cap in (64, 128):
            for k, n in sparse_options(v, cap).items():
                for _ in range(10):
                    ids = sorted(gen.choice(v, k, replace=False).tolist())
                    nums = gen.multinomial(n, gen.dirichlet(np.ones(k))).tolist()
                    idx = int(gen.choice(k, p=np.asarray(nums) / n))
                    x = ids[idx]
                    data = encode_sparse(ids, nums, x, (cap - 8) // 4)
                    assert decode_sparse(data, v, k, n) == (ids, nums, idx)
                    assert len(data) * 4 + 8 <= cap
