# Frozen forecast reconciliation

Reproduction code for the hierarchical forecasting study comparing nine reconciliation heads (BU/BUL/BUN, TD/TDL/TDN, HYB/HYBL/HYBN), classical and learned baselines, and soft coherence control. Within each dataset and foundation model, the methods share one set of frozen base forecasts.

## Rebuild the reported results on CPU

From the repository root, install `requirements-reporting.txt` in a reporting environment. The command below uses the retained test metrics and validation choices without model weights or competition downloads.

```shell
python scripts/analysis/render_full_validation_hyb_revision.py --output runs/manuscript-displays
```

The renderer verifies the archived inputs, rebuilds Table 2 and Figures 2, 3, 5 and 6, and copies the verified Table 3 and Figure 4 displays. Table 1 is supplied in `results/tables/data_en.tex`. Earlier exploration of the learned HYB design followed inspection of results from the same test windows. In the reported run, the design was fixed. The full validation segment determined checkpoint, weight decay, fixed penalty and budget-model choices before scoring. The [current manuscript evidence](results/manuscript_full_validation/README.md) documents sources, selection and timing. The original equal-weight results and their figures remain in the historical evidence directories.

## Prepare the competition inputs

Obtain the original inputs from their distributors. The code license covers the software. Each dataset and model has its own terms. The repository includes the hierarchy definitions and summing matrices. Install pandas, NumPy, PyYAML, torch and openpyxl for the preparation and validation commands.

| Dataset | Input | Source |
| --- | --- | --- |
| Walmart | `sales_train_evaluation.csv` | [M5 Forecasting Accuracy competition](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data) |
| GEFCom2017F | `load.xlsx` from the Final Match archive | [Competition paper and supplementary data](https://doi.org/10.1016/j.ijforecast.2019.02.006) · [IEEE PES dataset record](https://ieee-pes-data-sharing.org/datasets/detail/ca195e5b-c607-4897-94b1-8f45b7baa7b6) |

```shell
python scripts/data/prepare_competition_data.py walmart /path/to/sales_train_evaluation.csv
python scripts/data/prepare_competition_data.py gefcom2017f /path/to/load.xlsx
python scripts/data/validate_data.py --config configs/data/walmart.yaml
python scripts/data/validate_data.py --config configs/data/gefcom2017f.yaml
```

Preparation verifies the timestamps, ordered node names and all-node values against the paper fingerprints before writing the CSVs. The Walmart hierarchy aggregates item sales by store and category. The GEFCom hierarchy aggregates 141 bottom meters after time interpolation of the seven missing hours. The forecasting protocol excludes origins affected by these imputed hours.

## Rerun the experiments

Follow [the experiment instructions](scripts/README.md) for the locked base-model revisions, forecast generation, non-hybrid methods and the current learned HYB workflow. Frozen inference uses Chronos-2 and TimesFM 2.5 with no dataset-specific gradient updates. Within each base-model/dataset pair, every reconciliation strategy uses the same base forecasts. Generating the forecasts requires access to the model checkpoints. The full experiment uses separate model and classical-baseline environments.

The `plan` command lists all candidate jobs without starting inference or fitting:

```shell
python scripts/experiments/run_paper_experiments.py plan
```

Source and tests are in `src/` and `tests/`. Experiment definitions are in `configs/`. Retained numerical outputs are in `results/`. Code is distributed under the [MIT License](LICENSE).
