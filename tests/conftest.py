import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def raw():
    """120 operating points, each in all six consumer orderings, like the real dataset."""
    from itertools import permutations

    rng = np.random.default_rng(42)
    rows = []
    for _ in range(120):
        tau, g, p = rng.uniform(0.5, 10, 4), rng.uniform(0.05, 1, 4), -rng.uniform(0.5, 2, 3)
        for a, b, c in permutations((1, 2, 3)):
            order = [0, a, b, c]
            power = [-p.sum(), p[a - 1], p[b - 1], p[c - 1]]
            rows.append([*tau[order], *power, *g[order]])
    cols = [f"{k}{i}" for k in ("tau", "p", "g") for i in range(1, 5)]
    return pd.DataFrame(rows, columns=cols)


@pytest.fixture
def labels(raw):
    gain = (raw[[f"tau{i}" for i in range(1, 5)]].to_numpy() * raw[[f"g{i}" for i in range(1, 5)]].to_numpy()).mean(1)
    return (gain > np.median(gain)).astype(int)
