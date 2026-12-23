"""Train, validation and test splitting.

What it does: Decides which rows the model trains on and which it is tested on.
Changed from v4.2: New file. The random split is the original one. The grouped split is new.
Why: The dataset holds 10,000 grid setups, each stored six times with nodes 2 to 4 reordered
    (3 x 2 x 1 = 6 orderings). A random split puts copies of one setup on both sides, so the
    model is tested on setups it has already seen. A grouped split keeps all six together.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from .config import Config


def operating_point_groups(X_raw: pd.DataFrame) -> np.ndarray:
    """Give every row an id shared by all node permutations of the same point."""
    tau = X_raw[["tau2", "tau3", "tau4"]].to_numpy(float)
    g = X_raw[["g2", "g3", "g4"]].to_numpy(float)
    # Sorting removes the order of nodes 2 to 4, so all six copies produce the same key.
    # Node 1 is the producer and never moves, so it is not sorted.
    key = np.column_stack(
        [
            X_raw["tau1"],
            np.sort(tau, axis=1),
            X_raw["g1"],
            np.sort(g, axis=1),
        ]
    ).round(5)
    frame = pd.DataFrame(key)
    return frame.groupby(list(frame.columns)).ngroup().to_numpy()


def shared_point_fraction(X_raw: pd.DataFrame, train_idx, test_idx) -> float:
    """Share of test rows whose operating point also appears in training."""
    groups = operating_point_groups(X_raw)
    return float(np.isin(groups[test_idx], groups[train_idx]).mean())


def split_indices(X_raw: pd.DataFrame, y: np.ndarray, cfg: Config):
    """Return positional (train+validation, train, validation, test) indices.

    "random" is the row-wise stratified split behind the published artifacts.
    "grouped" keeps permuted copies together, so the test set is truly unseen.
    """
    rows = np.arange(len(y))
    seed = cfg.random_state
    if cfg.split_strategy == "random":
        trainval, test = train_test_split(rows, test_size=cfg.test_size, stratify=y, random_state=seed)
        train, val = train_test_split(trainval, test_size=cfg.val_size, stratify=y[trainval], random_state=seed)
        return trainval, train, val, test
    if cfg.split_strategy == "grouped":
        groups = operating_point_groups(X_raw)
        outer = GroupShuffleSplit(1, test_size=cfg.test_size, random_state=seed)
        trainval, test = next(outer.split(rows, y, groups))
        inner = GroupShuffleSplit(1, test_size=cfg.val_size, random_state=seed)
        tr, va = next(inner.split(trainval, y[trainval], groups[trainval]))
        # Shuffle so the streaming simulation does not replay the six copies back to back.
        test = np.random.default_rng(seed).permutation(test)
        return trainval, trainval[tr], trainval[va], test
    raise ValueError(f"Unknown split_strategy: {cfg.split_strategy!r}")
