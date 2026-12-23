# A.G.N.E.S.

**Adaptive Grid Neural Engineering System: does a near-perfect grid stability model stay reliable once it is deployed?**

Machine learning models score close to 100% on the standard smart grid stability benchmark. A.G.N.E.S. trains one of those models, then tests it under conditions a benchmark leaves out: sensor noise, drifting parameters, adversarial inputs and unseen operating points.

Final-year project by Husain Ali Al Hashem, University of Portsmouth, 2025 to 2026. Supervised by Dr Shamsul Masum.

## Main results

| Test | Hybrid model |
|---|---|
| Benchmark test set, random split | AUC 1.000, 6 errors in 12,000 |
| Same model and settings, no operating point shared with training | AUC 0.996, 324 errors in 12,000 |
| Gaussian noise at 20% | AUC 0.981 |
| Simulated stream with corrupted sensors, before drift | AUC 0.935 |
| Same stream, after both drifts | AUC 0.883 |
| Synthetic operating points | AUC 0.853 |

The second row uses `artifacts/split_comparison.json`. All other rows use the published random-split run.

![AUC as Gaussian noise increases](artifacts/figures/fig05_noise_robustness.png)

## Read this before using the benchmark numbers

**The random split leaks.** The 60,000-row dataset is 10,000 simulated operating points, each stored six times with the consumer nodes reordered. In a random split, every test point also has a reordered copy in training, so the model has effectively seen it. Keeping the copies together gives a fairer test:

| Seed 42 | Random split | Grouped split |
|---|---|---|
| Accuracy | 99.9% | 97.3% |
| AUC | 1.000 | 0.996 |
| Missed instabilities | 0 | 156 |
| FGSM flip rate at ε = 0.10, hybrid | 11.0% | 21.7% |
| FGSM flip rate at ε = 0.10, SVM alone | 32.4% | 30.2% |

This comparison refits the models with the published features and hyperparameters, so its random-split column differs slightly from the published run.

Other limits:

- **Early drift alerts were false alarms.** Drift starts at batch 40. Page-Hinkley (batch 9) and CUSUM (batch 34) fired before it. PSI fired at batch 55, 15 batches after drift began.
- **Drifted samples keep their original labels.** Real changes to τ and g could change whether the grid is stable, so the streaming results measure sensitivity to shifted inputs, not true field performance.
- **Synthetic labels are approximate.** They come from a linear formula fitted to the original data (R² = 0.82).
- **The data is simulated.** Nothing here has been tested on a real grid.

## How it works

```
12 raw parameters → 48 physics-informed features → 14 selected (RFECV)
        → SVM + Random Forest → calibration → logistic meta-learner → P(unstable)
```

The features come from Decentral Smart Grid Control physics, using reaction time τ and price elasticity g:

| Feature | Formula | Meaning |
|---|---|---|
| `F_gain` | τ × g | Feedback gain. Ranked first by SHAP in every drift phase |
| `D_eff` | g / τ | Effective damping |
| `H_net` | std / mean of `D_eff` | How uneven the network is |
| `V_weak` | max(\|p\| / g) | Most vulnerable node |

## Quick start

Needs Python 3.13 or newer. Tested on 3.13 and 3.14.

```bash
git clone https://github.com/RedRemu/A.G.N.E.S.git
cd A.G.N.E.S
pip install -e ".[full]"

python -m agnes                                              # published setup
python -m agnes --split grouped --output-dir runs/grouped    # recommended for new work
python -m scripts.check_split_leakage                        # reproduce the leakage check
```

The full run tunes three models and can take a while. For a faster run, use `--trials 3`. Run `python -m agnes --help` for all options.

`--split grouped` separates the train, validation and test sets. Tuning and cross-validation inside the training set still use row-wise folds.

## Repository layout

| Path | What is there |
|---|---|
| `agnes/pipeline.py` | The whole study, one method per stage |
| `agnes/features.py`, `models.py`, `tuning.py` | Features, models and hyperparameter search |
| `agnes/splitting.py` | Random and grouped splits |
| `agnes/robustness.py`, `streaming.py`, `drift.py` | Stress tests, stream simulation and drift detectors |
| `agnes/conformal.py`, `evaluation.py`, `explain.py` | Uncertainty, metrics and SHAP |
| `artifacts/` | Published results and 19 numbered figures |
| `docs/WALKTHROUGH.md` | Old code against new, with the reasons |
| `tests/` | Unit tests, run on every push |

New to the code? The [walkthrough](docs/WALKTHROUGH.md) maps the original script to this layout and explains what changed.

## Development

```bash
pip install -e ".[full,dev]"
pytest
ruff check agnes tests
```

## Data and methods

- Dataset: Electrical Grid Stability Simulated Data, V. Arzamasov, UCI Machine Learning Repository, in its augmented 60,000-row form.
- Methods: split conformal prediction (Vovk et al., 2005), FGSM (Goodfellow et al., 2015), CUSUM (Page, 1954), Page-Hinkley (Hinkley, 1971).

## Licence

See [LICENSE](LICENSE).
