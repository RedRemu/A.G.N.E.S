"""Compare a row-wise random split with one that keeps permuted copies together.

Run from the repository root: python -m scripts.check_split_leakage
"""

from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score

from agnes.config import Config
from agnes.data import load_dataset
from agnes.features import engineer_features
from agnes.splitting import shared_point_fraction, split_indices


def main() -> None:
    X, y = load_dataset(Config().data_path)
    features = engineer_features(X)
    print(f"{'split':8} {'seed':>4} {'shared points':>14} {'AUC':>7} {'accuracy':>9} {'errors':>7}")
    for strategy in ("random", "grouped"):
        for seed in (0, 42, 2026):
            trainval, _, _, test = split_indices(X, y, Config(split_strategy=strategy, random_state=seed))
            model = RandomForestClassifier(200, class_weight="balanced", random_state=seed, n_jobs=-1)
            model.fit(features.iloc[trainval], y[trainval])
            p = model.predict_proba(features.iloc[test])[:, 1]
            pred = (p >= 0.5).astype(int)
            shared = shared_point_fraction(X, trainval, test)
            print(
                f"{strategy:8} {seed:4d} {shared:13.1%} {roc_auc_score(y[test], p):8.4f}"
                f" {accuracy_score(y[test], pred):9.4f} {(pred != y[test]).sum():7d}"
            )


if __name__ == "__main__":
    main()
