# Run the forecasting and reconciliation workflows

Run commands from the repository root. Follow the [data preparation and
installation steps](../README.md#1-prepare-the-data) first. The model
environment runs frozen inference and neural heads. In a separate Python 3.11
environment, install the CPU baselines and statistical-analysis dependencies:

```shell
python -m pip install -r requirements-baseline.txt
```

Keep the same source checkout and run directory throughout fitting, selection,
and scoring. The run records bind the code and inputs to their hashes.

## 1. Generate the base forecasts

Run these commands in the model environment, after preparing both datasets
and making sure Git reports a clean worktree.

```shell
python scripts/experiments/generate_base_forecasts.py --config configs/data/walmart.yaml --base chronos2 --experiment-id reader_walmart --device cuda
python scripts/experiments/generate_base_forecasts.py --config configs/data/walmart.yaml --base timesfm25 --experiment-id reader_walmart --device cuda
python scripts/experiments/generate_base_forecasts.py --config configs/data/gefcom2017f.yaml --base chronos2 --experiment-id reader_gefcom --device cuda
python scripts/experiments/generate_base_forecasts.py --config configs/data/gefcom2017f.yaml --base timesfm25 --experiment-id reader_gefcom --device cuda
```

The registry also records the Walmart-only Chronos-2-Synth sensitivity arm.
The four main forecast archives and their matching `.meta.json` files feed both
reconciliation workflows. Create `runs/inputs.json` with the following mapping.
Paths are relative to the mapping file.

```json
{
  "walmart/chronos2": "../results/raw_local/base_forecasts/walmart/walmart_chronos2__experiment-reader_walmart.npz",
  "walmart/timesfm25": "../results/raw_local/base_forecasts/walmart/walmart_timesfm25__experiment-reader_walmart.npz",
  "gefcom2017f/chronos2": "../results/raw_local/base_forecasts/gefcom2017f/gefcom2017f_chronos2__experiment-reader_gefcom.npz",
  "gefcom2017f/timesfm25": "../results/raw_local/base_forecasts/gefcom2017f/gefcom2017f_timesfm25__experiment-reader_gefcom.npz"
}
```

## 2. Fit the batch comparisons

The batch runner implements BU and TD strategies, the direct mapping controls,
the baselines, and the earlier equal-weight HYB recipe. Section 3 runs the
current learned HYB separately. The `plan` subcommand enumerates the protocol
without opening the datasets. `--list-tasks` shows indices for individual
candidate jobs.

In the model environment:

```shell
python scripts/experiments/run_paper_experiments.py plan
python scripts/experiments/run_paper_experiments.py fit --run runs/batch --inputs runs/inputs.json --group core --all --device cuda --methods BU BUL BUN TD TDL TDN HYB HYBL HYBN bottom_mlp_plain td_features_mlp_plain allnode_mlp_plain
```

In the CPU baseline environment, complete the same frozen grid and select the
core configuration. Elasso fits follow the listed order to preserve warm
starts.

```shell
python scripts/experiments/run_paper_experiments.py fit --run runs/batch --group core --all --methods base MO-L1 MO-L2 ols wls_var wls_struct mint_shrink RF LightGBM Elasso_adapted --jobs 1
python scripts/experiments/run_paper_experiments.py select --run runs/batch --group core
```

Back in the model environment, complete the validation penalty grid.

```shell
python scripts/experiments/run_paper_experiments.py fit --run runs/batch --group penalty --all --device cuda
python scripts/experiments/run_paper_experiments.py select --run runs/batch --group penalty
```

The default batch run locks the core and penalty choices before scoring.
Historical equal-weight budget reruns additionally require the original
validation selection file. To enable this workflow, pass
`--legacy-budget-architectures PATH` on the first core fit for a new run.
The file must provide `selected[dataset]["HYBN"]["architecture_id"]` for both
datasets. Then fit and select group `budget` and add `HYBN-eps0.5`,
`HYBN-eps1` and `HYBN-eps2` to the model evaluation command below. The run
binds the external file by SHA-256.

Review the run's selection receipts before confirming test access. The first
scoring command closes validation and fitting. Once a particular test has
started, an interrupted job requires investigation. Completed units are skipped
when scoring resumes.

```shell
python scripts/experiments/run_paper_experiments.py evaluate --run runs/batch --all --device cuda --confirm-selection-frozen --methods BU BUL BUN TD TDL TDN HYB HYBL HYBN bottom_mlp_plain td_features_mlp_plain allnode_mlp_plain HYBN-lam0.001 HYBN-lam0.003 HYBN-lam0.01 HYBN-lam0.03 HYBN-lam0.1 HYBN-lam0.3 HYBN-lam1 HYBN-lam3 HYBN-lam10
```

Then score the baseline units in the CPU baseline environment.

```shell
python scripts/experiments/run_paper_experiments.py evaluate --run runs/batch --all --confirm-selection-frozen --methods base MO-L1 MO-L2 ols wls_var wls_struct mint_shrink RF LightGBM Elasso_adapted
```

The `timing` entry point records reader-run inference costs separately, after
evaluation. See `run_paper_experiments.py timing --help` for its arguments.

## 3. Fit and evaluate the learned HYB strategies

Use the model environment with CUDA available for residual fitting. The anchor
fits run on CPU. The protocol and grids are in
[`configs/protocols/hyb_full_validation.json`](../configs/protocols/hyb_full_validation.json).

```shell
python scripts/experiments/full_validation_hyb/run.py check
python scripts/experiments/full_validation_hyb/run.py prepare --run runs/learned_hyb --inputs runs/inputs.json
python scripts/experiments/full_validation_hyb/run.py indices
```

Run all 36 anchor groups, then freeze the anchor selections. Run the 36
residual groups against those anchors, then freeze the validation selections.
For Bash:

```bash
set -e
for index in {0..35}; do
    python scripts/experiments/full_validation_hyb/run.py group --run runs/learned_hyb --phase anchor --index "$index"
done
python scripts/experiments/full_validation_hyb/run.py freeze --run runs/learned_hyb --phase anchor
for index in {0..35}; do
    python scripts/experiments/full_validation_hyb/run.py group --run runs/learned_hyb --phase residual --index "$index"
done
python scripts/experiments/full_validation_hyb/run.py freeze --run runs/learned_hyb --phase residual
```

Review `validation.csv` and `selection.json` in the run directory. Compute the
SHA-256 of the reviewed selection with `sha256sum` or PowerShell's
`Get-FileHash -Algorithm SHA256`. Supply the digest for preflight before
the one-time test evaluation.

```shell
python scripts/experiments/full_validation_hyb/evaluate.py preflight --run runs/learned_hyb --selection-sha256 YOUR_REVIEWED_SELECTION_SHA256
python scripts/experiments/full_validation_hyb/evaluate.py evaluate --run runs/learned_hyb --confirm-selection-frozen
```

## 4. Analyze reader-run outputs

For the batch workflow, run the analysis script in the CPU baseline
environment after completing all enabled test units.

```shell
python scripts/analysis/analyze_paper_results.py --run runs/batch
```

It computes aggregation over seed losses, paired comparisons, rank summaries
and timing tables from the batch formats. The HYB rows in these comparisons
use equal-weight HYB. The learned workflow instead writes its own accuracy,
coherence, same-setting comparisons against zero penalty and manifest in
`runs/learned_hyb/test/`.
