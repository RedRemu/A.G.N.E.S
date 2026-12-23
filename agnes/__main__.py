"""Command line entry point: python -m agnes

What it does: Turns options such as --split grouped into a Config, then runs the pipeline.
Changed from v4.2: New. v4.2 had no options, so changing a setting meant editing the script.
Why: You can try a setting without touching code, and the command records what you ran.
"""

from __future__ import annotations

import argparse
import warnings

from .config import Config
from .pipeline import AgnesPipeline


def parse_args(argv=None) -> Config:
    defaults = Config()
    p = argparse.ArgumentParser(prog="agnes", description="Run the A.G.N.E.S. smart grid stability pipeline.")
    p.add_argument("--data", default=defaults.data_path, help="path to the dataset (xlsx or csv)")
    p.add_argument("--output-dir", default=defaults.output_dir, help="where to write artifacts")
    p.add_argument(
        "--split",
        choices=["random", "grouped"],
        default=defaults.split_strategy,
        help="grouped keeps permuted copies of an operating point together",
    )
    p.add_argument("--seed", type=int, default=defaults.random_state)
    p.add_argument("--trials", type=int, default=defaults.optuna_n_trials, help="Optuna trials per model")
    p.add_argument("--jobs", type=int, default=defaults.optuna_n_jobs, help="parallel Optuna trials")
    a = p.parse_args(argv)
    return Config(
        data_path=a.data,
        output_dir=a.output_dir,
        split_strategy=a.split,
        random_state=a.seed,
        optuna_n_trials=a.trials,
        optuna_n_jobs=a.jobs,
    )


def main() -> None:
    warnings.filterwarnings("ignore")
    AgnesPipeline(parse_args()).run()


if __name__ == "__main__":
    main()
