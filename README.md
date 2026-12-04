# Frozen forecast reconciliation

This repository implements the nine reconciliation strategies and baselines
from the paper. All methods share the forecasts from frozen Chronos-2 and
TimesFM 2.5. Generate forecasts, model weights and metrics locally.

| Stage | Implementation | Configuration | Commands |
| --- | --- | --- | --- |
| Data preparation | `Data/`, `src/data/` | `configs/data/` | `scripts/data/` |
| Frozen base forecasts | `src/base_forecasts/` | `src/base_forecasts/registry.py` | `scripts/base_forecasts/` |
| Reconciliation | `src/reconciliation/` | `config.json` in each fitted method folder | `scripts/reconciliation/` |
| Results analysis | `src/analysis/` | Paper aggregation and rendering rules | `scripts/analysis/` |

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

| Paper methods | Implementation and configuration |
| --- | --- |
| BU and TD | [Bottom-up](src/reconciliation/strategies/bottom_up.py) and [top-down](src/reconciliation/strategies/top_down.py) |
| BUL, BUN, TDL, TDN | [BUL](src/reconciliation/strategies/bul), [BUN](src/reconciliation/strategies/bun), [TDL](src/reconciliation/strategies/tdl), [TDN](src/reconciliation/strategies/tdn) |
| HYB, HYBL, HYBN | [HYB](src/reconciliation/strategies/hyb), [HYBL](src/reconciliation/strategies/hybl), [HYBN](src/reconciliation/strategies/hybn) |
| MO-L1, MO-L2 | [Middle-out](src/reconciliation/baseline/middle_out.py) |
| OLS, WLS-var, WLS-struct, MinT-shrink | [Classical projections](src/reconciliation/baseline/classical.py) |
| RF, LightGBM, adapted Elasso | [RF](src/reconciliation/baseline/random_forest), [LightGBM](src/reconciliation/baseline/lightgbm), [Elasso](src/reconciliation/baseline/elasso_adapted) |

Fitted methods have a model and a `config.json` in their directory. The
family protocols in `configs/reconciliation/` supply the common experiment
settings. Validation checkpoints, test metrics and timing are written under
`runs/paper/methods/<method>/`. The test receipts stay with each workflow.

The [direct BU and TD mapping controls](src/reconciliation/ablation/direct_residual.py)
support the separate parameterization comparisons.

The [reconciliation commands](scripts/README.md#2-fit-and-select-on-validation)
fit on training origins and select on validation origins. A joint freeze binds
both selections to the same base forecast archives before either workflow
scores test targets. The HYB family uses the learned anchor. The equal-weight
mixture is a comparison for the anchor analysis. The reported windows were
inspected in earlier experiments, as recorded in the HYB protocol.

## 4. Analyze the results

The [analysis commands](scripts/README.md#4-build-the-paper-summaries)
collect the verified scores and write metrics, LaTeX tables and PDF figures
under `runs/paper/analysis/`. The analysis uses the completed evaluation
receipts and preserves the paper's seed and setting aggregation rules.

## Verify the installation

```shell
python -m scripts.reconciliation.run_bu_td_and_baselines plan
python -m scripts.reconciliation.hyb_family.train check
python -m unittest discover -s tests
```

These checks enumerate the protocol or use synthetic forecasts. The data
fingerprint test also runs when the corresponding processed series is present.
Source code is distributed under the [MIT License](LICENSE).
