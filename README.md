# Frozen forecast reconciliation

The repository implements nine reconciliation strategies and their comparisons
after frozen time-series foundation model inference. Forecasts are generated
once per dataset and foundation model and shared by all downstream methods.
Readers generate forecasts, checkpoints and metrics in their own checkout.

## 1. Prepare the data

Obtain the two input files from their distributors and store them outside the
repository. The hierarchy definitions
and summing matrices are in `Data/`. Dataset settings are in `configs/data/`.
The MIT license applies to the software. Consult the data distributors for
their terms.

| Dataset | Input | Source |
| --- | --- | --- |
| Walmart | `sales_train_evaluation.csv` | [M5 Forecasting Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data) |
| GEFCom2017F | `load.xlsx` from the Final Match archive | [Competition paper and supplementary data](https://doi.org/10.1016/j.ijforecast.2019.02.006) and [IEEE PES dataset record](https://ieee-pes-data-sharing.org/datasets/detail/ca195e5b-c607-4897-94b1-8f45b7baa7b6) |

Use Python 3.11 in a dedicated model environment. For the original CUDA 12.6
configuration, install the PyTorch wheel compatible with your GPU driver before
installing the model requirements. Run commands from the repository root.

```shell
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
python scripts/data/prepare_competition_data.py walmart PATH_TO_SALES_TRAIN_EVALUATION_CSV
python scripts/data/prepare_competition_data.py gefcom2017f PATH_TO_LOAD_XLSX
python scripts/data/validate_data.py --config configs/data/walmart.yaml
python scripts/data/validate_data.py --config configs/data/gefcom2017f.yaml
```

Preparation verifies timestamps, node order and all-node data values. The
chronological 80/10/10 split keeps all targets inside their respective segment.
The GEFCom2017F origin rules account for the seven interpolated hours.

## 2. Generate the base forecasts

[Generate the four forecast archives](scripts/README.md#1-generate-the-base-forecasts)
with Chronos-2 and TimesFM 2.5. The adapters and checkpoint revisions are in
`src/base_forecasts/`. Both models use frozen inference with no dataset-specific
gradient updates. The checkpoint revision and forecast identity are recorded in
each archive's metadata.

Generation requires a clean Git checkout. For a ZIP download, initialize local
Git history in the extracted repository before copying any inputs into it. These
commands create a local commit under a neutral identity:

```shell
git init
git add .
git -c user.name="Local Reader" -c user.email="reader@example.invalid" commit -m "Initialize source snapshot"
```

## 3. Fit and evaluate the reconciliation strategies

| Methods | Implementation and entry point |
| --- | --- |
| BU, BUL, BUN and TD, TDL, TDN | `src/strategies/` and the [batch workflow](scripts/README.md#2-fit-the-batch-comparisons) |
| HYB, HYBL and HYBN | `src/strategies/hybrid_weighting.py` and the [current learned HYB workflow](scripts/README.md#3-fit-and-evaluate-the-learned-hyb-strategies) |
| Unreconciled base, MO-L1, MO-L2, OLS, WLS-var, WLS-struct, MinT-shrink, RF, LightGBM and adapted Elasso | `src/baseline/` and the [batch workflow](scripts/README.md#2-fit-the-batch-comparisons) |
| Direct mapping controls | `src/ablation/` and the [batch workflow](scripts/README.md#2-fit-the-batch-comparisons) |

The batch workflow also includes the earlier equal-weight hybrid recipe. The
learned HYB workflow implements the current hybrid anchor, residual heads and
HYBN fixed penalties and budgets. It preserves the reported protocol of fixing
the design before the reported run and using full validation for model choices,
following earlier inspection of results from the same test windows.

Each workflow fits on training origins, freezes choices made on validation
origins, and records test access before scoring. Accuracy and coherence metrics
are in `src/evaluation/`. Report HYBN coherence nMAE alongside its accuracy.
The [analysis instructions](scripts/README.md#4-analyze-reader-run-outputs)
specify the outputs and the scope of the statistical analysis.

### Check the installation

```shell
python scripts/checks/check_strategies.py
python scripts/experiments/run_paper_experiments.py plan
python scripts/experiments/full_validation_hyb/run.py check
python -m unittest discover -s tests
```

The checks use synthetic inputs or enumerate the protocol. The GEFCom2017F
source fingerprint check runs when the processed series is present.
Generated data, forecast archives and run outputs are ignored by Git.
Source is distributed under the [MIT License](LICENSE).
