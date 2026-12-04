# Frozen forecast reconciliation

This repository implements the nine reconciliation strategies and baselines
from the paper. All methods share the forecasts from frozen Chronos-2 and
TimesFM 2.5. Generate forecasts, model weights and metrics locally.

| Stage | Implementation | Configuration | Commands |
| --- | --- | --- | --- |
| Data preparation | `Data/`, `src/data/` | `configs/data/` | `scripts/data/` |
| Frozen base forecasts | `src/base_forecasts/` | `src/base_forecasts/registry.py` | `scripts/base_forecasts/` |
| Reconciliation and evaluation | `src/reconciliation/` | `configs/reconciliation/` | `scripts/reconciliation/` |

## 1. Prepare the data

Download the two competition files into a directory outside this checkout.
`Data/` supplies the hierarchy definitions, node order and summing matrices.
The MIT license applies to the software. Consult the data distributors for
the terms governing the data.

| Dataset | Input | Source |
| --- | --- | --- |
| Walmart | `sales_train_evaluation.csv` | [M5 Forecasting Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data) |
| GEFCom2017F | `load.xlsx` from the Final Match archive | [Competition paper and supplementary data](https://doi.org/10.1016/j.ijforecast.2019.02.006) and [IEEE PES dataset record](https://ieee-pes-data-sharing.org/datasets/detail/ca195e5b-c607-4897-94b1-8f45b7baa7b6) |

Use Python 3.11. Install the PyTorch build compatible with your GPU driver
and install both requirements files. The commands below use CUDA 12.6.
Run the commands from the repository root.

```shell
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt -r requirements-baseline.txt
python scripts/data/prepare_dataset.py walmart PATH_TO_SALES_TRAIN_EVALUATION_CSV
python scripts/data/prepare_dataset.py gefcom2017f PATH_TO_LOAD_XLSX
python scripts/data/validate_dataset.py --config configs/data/walmart.yaml
python scripts/data/validate_dataset.py --config configs/data/gefcom2017f.yaml
```

The chronological 80/10/10 split keeps every forecast target inside its
segment. The GEFCom2017F origin rules account for the seven interpolated hours.
Processed series are ignored by Git.

## 2. Generate the base forecasts

Follow the [forecast generation commands](scripts/README.md#1-generate-the-base-forecasts).
The checkpoint revisions and adapter settings are in the registry and adapter
source. Both models use frozen inference with no dataset-specific gradient
updates. Each archive records the checkpoint revision, model identity and
forecast split.

Forecast generation binds the outputs to a clean Git checkout. If you
downloaded a ZIP or received a source directory, initialize a local commit there.

```shell
git init
git add .
git -c user.name="Local Reader" -c user.email="reader@example.invalid" commit -m "Initialize source snapshot"
```

## 3. Fit and evaluate the reconciliation strategies

The main comparison includes nine reconciliation strategies, nine baselines,
and the original unreconciled forecasts. Seven strategies use fitted models.

| Paper methods | Implementation under `src/reconciliation/` |
| --- | --- |
| BU, BUL, BUN | [`strategies/bottom_up.py`](src/reconciliation/strategies/bottom_up.py) |
| TD, TDL, TDN | [`strategies/top_down.py`](src/reconciliation/strategies/top_down.py) |
| HYB, HYBL, HYBN | [`strategies/hybrid.py`](src/reconciliation/strategies/hybrid.py) |
| MO-L1, MO-L2 | [`baseline/middle_out.py`](src/reconciliation/baseline/middle_out.py) |
| OLS, WLS-var, WLS-struct, MinT-shrink | [`baseline/classical.py`](src/reconciliation/baseline/classical.py) |
| Random Forest (RF) | [`baseline/random_forest.py`](src/reconciliation/baseline/random_forest.py) |
| LightGBM | [`baseline/lightgbm.py`](src/reconciliation/baseline/lightgbm.py) |
| Adapted Elasso | [`baseline/elasso_adapted.py`](src/reconciliation/baseline/elasso_adapted.py) |

The [direct BU and TD mapping controls](src/reconciliation/ablation/direct_residual.py)
support the separate parameterization comparisons.

The [reconciliation commands](scripts/README.md#2-fit-and-select-on-validation)
fit on training origins and select on validation origins. A joint freeze binds
both selections to the same base forecast archives before either workflow
scores test targets. The HYB family uses the learned anchor. The equal-weight
mixture is a comparison for the anchor analysis. The reported windows were
inspected in earlier experiments, as recorded in the HYB protocol.

The [reporting commands](scripts/README.md#4-build-the-paper-summaries)
produce accuracy, ranks, paired reductions, coherence budgets and costs.
The generated outputs stay inside the ignored `runs/` directory.

## Verify the installation

```shell
python -m scripts.reconciliation.run_bu_td_and_baselines plan
python -m scripts.reconciliation.hyb_family.train check
python -m unittest discover -s tests
```

These checks enumerate the protocol or use synthetic forecasts. The data
fingerprint test also runs when the corresponding processed series is present.
Source code is distributed under the [MIT License](LICENSE).
