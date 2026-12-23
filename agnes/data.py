"""Dataset loading.

What it does: Reads the spreadsheet and returns inputs X and labels y (1 = unstable).
Changed from v4.2: Moved unchanged.
Why: stab and stabf are dropped from X because they are the answer. Leaving them in would be
    cheating.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def load_dataset(path: str | Path) -> tuple[pd.DataFrame, np.ndarray]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    if path.suffix.lower() in (".xlsx", ".xls"):
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path)
    if "stabf" not in df.columns:
        raise ValueError("'stabf' column missing.")
    drop_cols = [c for c in ["stab", "stabf"] if c in df.columns]
    X = df.drop(columns=drop_cols).select_dtypes(include=[np.number]).copy()
    y_raw = df["stabf"].astype(str).str.strip().str.lower()
    mapping = {"stable": 0, "unstable": 1, "0": 0, "1": 1}
    y = y_raw.map(mapping)
    if y.isna().any():
        raise ValueError(f"Unmapped stabf values: {sorted(y_raw[y.isna()].unique().tolist())}")
    return X, y.to_numpy(dtype=int)
