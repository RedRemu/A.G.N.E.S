# Why the code changed: v4.2 to v4.3

A.G.N.E.S. began as one long script written for a final-year project. Version 4.3 reorganises it so that other people can read, test and question it. It also adds a fairer way to evaluate the model.

The original is still available: [`nexus_engine_v4.py` at v4.2](https://github.com/RedRemu/A.G.N.E.S/blob/3524840bbdc9055e18ba8dcd3c6511ffa0bd3adf/nexus_engine_v4.py).

## Reasons for the change

| Problem in v4.2 | What v4.3 does |
|---|---|
| The random split put copies of the same grid setup in both training and testing | Adds a grouped split that keeps the copies together, and reports both results |
| One file of 3,552 lines, with a `main()` of nearly 900 | One file per topic, and a pipeline of 27 named stages |
| Changing a setting meant editing the script | Command line options |
| No automated tests | Unit tests that run on every push |
| The README did not state the main limitations | Limitations are listed next to the results |

## What did not change

The calculations were moved, not rewritten. On a reduced test run, all 42 output files matched v4.2, apart from timings, run metadata and one line of description. The p-value fix below was made after that comparison.

The published results in `artifacts/` still come from the original random split, which remains the default so they can be reproduced.

## Changes in detail

### 1. A fair way to split the data

The dataset stores each grid setup six times with the nodes reordered. The original split ignored that, so every test row had a copy in training.

```python
# v4.2
train_test_split(X_full, y, test_size=0.2, stratify=y)

# v4.3, with --split grouped
GroupShuffleSplit(1, test_size=0.2).split(rows, y, groups)
```

With the fair split, accuracy goes from 99.9% to 97.3%. The original split is still the default so the published results can be reproduced. See [`splitting.py`](../agnes/splitting.py).

### 2. A p-value that could go above 1

```python
# v4.2
p_value = 2 * min((diffs >= 0).mean(), (diffs <= 0).mean())

# v4.3
p_value = min(1.0, 2 * min((diffs >= 0).mean(), (diffs <= 0).mean()))
```

When two models tie, a difference of 0 counts on both sides. One test run gave 1.88, and a probability cannot be above 1. The published value, 0.987, is not affected.

### 3. No hidden global in the hybrid model

```python
# v4.2: reads a variable defined somewhere else in the file
n_jobs=CFG.model_n_jobs

# v4.3: uses the model it was given
n_jobs=self.rf_model.n_jobs
```

### 4. Options on the command line

```bash
# v4.2: edit the script, then
python nexus_engine_v4.py

# v4.3
python -m agnes --split grouped --seed 0 --output-dir runs/seed0
```

The old command still works.

### 5. `main()` became stages

The original `main()` was nearly 900 lines. It is now a class with 27 named methods, run in the order given by `STAGES`. Values that later stages need are stored on `self`:

```python
# v4.2
X_train = X_train_full[selected_features]

# v4.3
self.X_train = self.X_train_full[self.selected_features]
```

## Where each function went

<details>
<summary>Full map from the original script to the new files</summary>

| Function | v4.2 | Now in |
|---|---|---|
| `Config` | [lines 166 to 287](https://github.com/RedRemu/A.G.N.E.S/blob/3524840bbdc9055e18ba8dcd3c6511ffa0bd3adf/nexus_engine_v4.py#L166-L287) | [`config.py`](../agnes/config.py) |
| `resolve_parallelism` | [lines 290 to 305](https://github.com/RedRemu/A.G.N.E.S/blob/3524840bbdc9055e18ba8dcd3c6511ffa0bd3adf/nexus_engine_v4.py#L290-L305) | [`config.py`](../agnes/config.py) |
| `load_dataset` | [lines 366 to 385](https://github.com/RedRemu/A.G.N.E.S/blob/3524840bbdc9055e18ba8dcd3c6511ffa0bd3adf/nexus_engine_v4.py#L366-L385) | [`data.py`](../agnes/data.py) |
| `engineer_features` | [lines 398 to 477](https://github.com/RedRemu/A.G.N.E.S/blob/3524840bbdc9055e18ba8dcd3c6511ffa0bd3adf/nexus_engine_v4.py#L398-L477) | [`features.py`](../agnes/features.py) |
| `run_rfecv` | [lines 487 to 513](https://github.com/RedRemu/A.G.N.E.S/blob/3524840bbdc9055e18ba8dcd3c6511ffa0bd3adf/nexus_engine_v4.py#L487-L513) | [`features.py`](../agnes/features.py) |
| `operating_point_groups` | new | [`splitting.py`](../agnes/splitting.py) |
| `shared_point_fraction` | new | [`splitting.py`](../agnes/splitting.py) |
| `split_indices` | new | [`splitting.py`](../agnes/splitting.py) |
| `optimise_svm` | [lines 520 to 536](https://github.com/RedRemu/A.G.N.E.S/blob/3524840bbdc9055e18ba8dcd3c6511ffa0bd3adf/nexus_engine_v4.py#L520-L536) | [`tuning.py`](../agnes/tuning.py) |
| `optimise_rf` | [lines 538 to 556](https://github.com/RedRemu/A.G.N.E.S/blob/3524840bbdc9055e18ba8dcd3c6511ffa0bd3adf/nexus_engine_v4.py#L538-L556) | [`tuning.py`](../agnes/tuning.py) |
| `optimise_lgbm` | [lines 558 to 581](https://github.com/RedRemu/A.G.N.E.S/blob/3524840bbdc9055e18ba8dcd3c6511ffa0bd3adf/nexus_engine_v4.py#L558-L581) | [`tuning.py`](../agnes/tuning.py) |
| `run_parallel_hpo` | [lines 584 to 616](https://github.com/RedRemu/A.G.N.E.S/blob/3524840bbdc9055e18ba8dcd3c6511ffa0bd3adf/nexus_engine_v4.py#L584-L616) | [`tuning.py`](../agnes/tuning.py) |
| `build_models` | [lines 623 to 653](https://github.com/RedRemu/A.G.N.E.S/blob/3524840bbdc9055e18ba8dcd3c6511ffa0bd3adf/nexus_engine_v4.py#L623-L653) | [`models.py`](../agnes/models.py) |
| `_make_calibrated` | [lines 660 to 680](https://github.com/RedRemu/A.G.N.E.S/blob/3524840bbdc9055e18ba8dcd3c6511ffa0bd3adf/nexus_engine_v4.py#L660-L680) | [`models.py`](../agnes/models.py) |
| `calibrate_models` | [lines 683 to 688](https://github.com/RedRemu/A.G.N.E.S/blob/3524840bbdc9055e18ba8dcd3c6511ffa0bd3adf/nexus_engine_v4.py#L683-L688) | [`models.py`](../agnes/models.py) |
| `StackingHybridSVMRF` | [lines 717 to 800](https://github.com/RedRemu/A.G.N.E.S/blob/3524840bbdc9055e18ba8dcd3c6511ffa0bd3adf/nexus_engine_v4.py#L717-L800) | [`models.py`](../agnes/models.py) |
| `expected_calibration_error` | [lines 690 to 710](https://github.com/RedRemu/A.G.N.E.S/blob/3524840bbdc9055e18ba8dcd3c6511ffa0bd3adf/nexus_engine_v4.py#L690-L710) | [`evaluation.py`](../agnes/evaluation.py) |
| `compute_metrics` | [lines 807 to 822](https://github.com/RedRemu/A.G.N.E.S/blob/3524840bbdc9055e18ba8dcd3c6511ffa0bd3adf/nexus_engine_v4.py#L807-L822) | [`evaluation.py`](../agnes/evaluation.py) |
| `risk_index` | [lines 824 to 831](https://github.com/RedRemu/A.G.N.E.S/blob/3524840bbdc9055e18ba8dcd3c6511ffa0bd3adf/nexus_engine_v4.py#L824-L831) | [`evaluation.py`](../agnes/evaluation.py) |
| `calibration_analysis` | [lines 833 to 866](https://github.com/RedRemu/A.G.N.E.S/blob/3524840bbdc9055e18ba8dcd3c6511ffa0bd3adf/nexus_engine_v4.py#L833-L866) | [`evaluation.py`](../agnes/evaluation.py) |
| `optimise_thresholds` | [lines 873 to 928](https://github.com/RedRemu/A.G.N.E.S/blob/3524840bbdc9055e18ba8dcd3c6511ffa0bd3adf/nexus_engine_v4.py#L873-L928) | [`evaluation.py`](../agnes/evaluation.py) |
| `paired_bootstrap_auc_test` | [lines 987 to 1026](https://github.com/RedRemu/A.G.N.E.S/blob/3524840bbdc9055e18ba8dcd3c6511ffa0bd3adf/nexus_engine_v4.py#L987-L1026) | [`evaluation.py`](../agnes/evaluation.py) |
| `compute_learning_curves` | [lines 1033 to 1052](https://github.com/RedRemu/A.G.N.E.S/blob/3524840bbdc9055e18ba8dcd3c6511ffa0bd3adf/nexus_engine_v4.py#L1033-L1052) | [`evaluation.py`](../agnes/evaluation.py) |
| `conformal_prediction` | [lines 935 to 980](https://github.com/RedRemu/A.G.N.E.S/blob/3524840bbdc9055e18ba8dcd3c6511ffa0bd3adf/nexus_engine_v4.py#L935-L980) | [`conformal.py`](../agnes/conformal.py) |
| `add_relative_noise` | [lines 1855 to 1860](https://github.com/RedRemu/A.G.N.E.S/blob/3524840bbdc9055e18ba8dcd3c6511ffa0bd3adf/nexus_engine_v4.py#L1855-L1860) | [`robustness.py`](../agnes/robustness.py) |
| `make_ood_scaled` | [lines 1862 to 1869](https://github.com/RedRemu/A.G.N.E.S/blob/3524840bbdc9055e18ba8dcd3c6511ffa0bd3adf/nexus_engine_v4.py#L1862-L1869) | [`robustness.py`](../agnes/robustness.py) |
| `boundary_sensitivity_test` | [lines 1871 to 1884](https://github.com/RedRemu/A.G.N.E.S/blob/3524840bbdc9055e18ba8dcd3c6511ffa0bd3adf/nexus_engine_v4.py#L1871-L1884) | [`robustness.py`](../agnes/robustness.py) |
| `monte_carlo_noise_test` | [lines 1886 to 1894](https://github.com/RedRemu/A.G.N.E.S/blob/3524840bbdc9055e18ba8dcd3c6511ffa0bd3adf/nexus_engine_v4.py#L1886-L1894) | [`robustness.py`](../agnes/robustness.py) |
| `fgsm_adversarial_test` | [lines 1059 to 1114](https://github.com/RedRemu/A.G.N.E.S/blob/3524840bbdc9055e18ba8dcd3c6511ffa0bd3adf/nexus_engine_v4.py#L1059-L1114) | [`robustness.py`](../agnes/robustness.py) |
| `streaming_simulation` | [lines 1121 to 1337](https://github.com/RedRemu/A.G.N.E.S/blob/3524840bbdc9055e18ba8dcd3c6511ffa0bd3adf/nexus_engine_v4.py#L1121-L1337) | [`streaming.py`](../agnes/streaming.py) |
| `_sequential_threshold` | [lines 1340 to 1347](https://github.com/RedRemu/A.G.N.E.S/blob/3524840bbdc9055e18ba8dcd3c6511ffa0bd3adf/nexus_engine_v4.py#L1340-L1347) | [`drift.py`](../agnes/drift.py) |
| `compute_cusum_per_batch` | [lines 1350 to 1396](https://github.com/RedRemu/A.G.N.E.S/blob/3524840bbdc9055e18ba8dcd3c6511ffa0bd3adf/nexus_engine_v4.py#L1350-L1396) | [`drift.py`](../agnes/drift.py) |
| `compute_page_hinkley` | [lines 1399 to 1448](https://github.com/RedRemu/A.G.N.E.S/blob/3524840bbdc9055e18ba8dcd3c6511ffa0bd3adf/nexus_engine_v4.py#L1399-L1448) | [`drift.py`](../agnes/drift.py) |
| `compute_psi` | [lines 1541 to 1565](https://github.com/RedRemu/A.G.N.E.S/blob/3524840bbdc9055e18ba8dcd3c6511ffa0bd3adf/nexus_engine_v4.py#L1541-L1565) | [`drift.py`](../agnes/drift.py) |
| `compute_kl_divergence` | [lines 1568 to 1588](https://github.com/RedRemu/A.G.N.E.S/blob/3524840bbdc9055e18ba8dcd3c6511ffa0bd3adf/nexus_engine_v4.py#L1568-L1588) | [`drift.py`](../agnes/drift.py) |
| `compute_feature_psi_per_batch` | [lines 1792 to 1848](https://github.com/RedRemu/A.G.N.E.S/blob/3524840bbdc9055e18ba8dcd3c6511ffa0bd3adf/nexus_engine_v4.py#L1792-L1848) | [`drift.py`](../agnes/drift.py) |
| `generate_synthetic_dsgc` | [lines 1463 to 1535](https://github.com/RedRemu/A.G.N.E.S/blob/3524840bbdc9055e18ba8dcd3c6511ffa0bd3adf/nexus_engine_v4.py#L1463-L1535) | [`generalisation.py`](../agnes/generalisation.py) |
| `cross_regime_validation` | [lines 1598 to 1665](https://github.com/RedRemu/A.G.N.E.S/blob/3524840bbdc9055e18ba8dcd3c6511ffa0bd3adf/nexus_engine_v4.py#L1598-L1665) | [`generalisation.py`](../agnes/generalisation.py) |
| `run_shap_analysis` | [lines 2063 to 2104](https://github.com/RedRemu/A.G.N.E.S/blob/3524840bbdc9055e18ba8dcd3c6511ffa0bd3adf/nexus_engine_v4.py#L2063-L2104) | [`explain.py`](../agnes/explain.py) |
| `shap_under_drift` | [lines 1679 to 1738](https://github.com/RedRemu/A.G.N.E.S/blob/3524840bbdc9055e18ba8dcd3c6511ffa0bd3adf/nexus_engine_v4.py#L1679-L1738) | [`explain.py`](../agnes/explain.py) |
| `auto_stabilize` | [lines 1909 to 2057](https://github.com/RedRemu/A.G.N.E.S/blob/3524840bbdc9055e18ba8dcd3c6511ffa0bd3adf/nexus_engine_v4.py#L1909-L2057) | [`stabiliser.py`](../agnes/stabiliser.py) |
| `generate_figures` | [lines 2175 to 2658](https://github.com/RedRemu/A.G.N.E.S/blob/3524840bbdc9055e18ba8dcd3c6511ffa0bd3adf/nexus_engine_v4.py#L2175-L2658) | [`figures.py`](../agnes/figures.py) |
| `export_for_browser` | [lines 2111 to 2157](https://github.com/RedRemu/A.G.N.E.S/blob/3524840bbdc9055e18ba8dcd3c6511ffa0bd3adf/nexus_engine_v4.py#L2111-L2157) | [`export.py`](../agnes/export.py) |
| `save_checkpoint` | [lines 2164 to 2168](https://github.com/RedRemu/A.G.N.E.S/blob/3524840bbdc9055e18ba8dcd3c6511ffa0bd3adf/nexus_engine_v4.py#L2164-L2168) | [`export.py`](../agnes/export.py) |
| `Console` | [lines 315 to 359](https://github.com/RedRemu/A.G.N.E.S/blob/3524840bbdc9055e18ba8dcd3c6511ffa0bd3adf/nexus_engine_v4.py#L315-L359) | [`console.py`](../agnes/console.py) |
| `main`, now `AgnesPipeline` | [lines 2665 to 3548](https://github.com/RedRemu/A.G.N.E.S/blob/3524840bbdc9055e18ba8dcd3c6511ffa0bd3adf/nexus_engine_v4.py#L2665-L3548) | [`pipeline.py`](../agnes/pipeline.py) |

One function was removed because nothing called it: `add_drift_detection_to_streaming`.

</details>

## Where to start reading

1. [`pipeline.py`](../agnes/pipeline.py): the `STAGES` list shows the whole study in order.
2. [`features.py`](../agnes/features.py): how grid physics becomes model inputs.
3. [`splitting.py`](../agnes/splitting.py): the data leak and its fix.
4. [`models.py`](../agnes/models.py): how the SVM and Random Forest are combined.
5. [`streaming.py`](../agnes/streaming.py) and [`drift.py`](../agnes/drift.py): what happens after deployment.

Each file in `agnes/` opens with a short note on what it does, what changed and why.
