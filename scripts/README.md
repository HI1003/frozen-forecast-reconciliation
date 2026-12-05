# Paper reproduction commands

Run from the repository root after [installation and data preparation](../README.md#1-prepare-the-data).
Keep the same source checkout and run directory throughout.

## 1. Generate the base forecasts

To check the inference environment first, optionally run
`python scripts/base_forecasts/check_inference.py --config configs/data/walmart.yaml --base chronos2 --level api`.
The check loads the real checkpoint, uses a few validation contexts and prints
diagnostics. The generate command writes the forecast archives.

```shell
python scripts/base_forecasts/generate.py --config configs/data/walmart.yaml --base chronos2 --experiment-id reader --device cuda
python scripts/base_forecasts/generate.py --config configs/data/walmart.yaml --base timesfm25 --experiment-id reader --device cuda
python scripts/base_forecasts/generate.py --config configs/data/gefcom2017f.yaml --base chronos2 --experiment-id reader --device cuda
python scripts/base_forecasts/generate.py --config configs/data/gefcom2017f.yaml --base timesfm25 --experiment-id reader --device cuda
```

Both workflows use the same four archives and metadata sidecars. Create
`runs/inputs.json`. Its paths are relative to the mapping file.

```json
{
  "walmart/chronos2": "base_forecasts/reader/walmart/walmart_chronos2.npz",
  "walmart/timesfm25": "base_forecasts/reader/walmart/walmart_timesfm25.npz",
  "gefcom2017f/chronos2": "base_forecasts/reader/gefcom2017f/gefcom2017f_chronos2.npz",
  "gefcom2017f/timesfm25": "base_forecasts/reader/gefcom2017f/gefcom2017f_timesfm25.npz"
}
```

The registry also supplies the Walmart-only Chronos-2-Synth sensitivity arm.
Use a separate experiment ID and pass `--allow-sensitivity` to generate it.
The main paper workflows use the four archives listed above.

## 2. Fit and select on validation

The batch contains 5,112 entries covering BU and TD, two direct controls,
the unreconciled forecasts, and nine baselines. The first command prints the
grid. Optionally, use `--list-tasks` and fit one entry at a time with
`--task INDEX`. Keep the Elasso path in its listed order. RF and LightGBM
fit separate regressors per bottom series and reuse the saved fits selected
on validation.

For BUL and TDL, tied validation MAE favors the earlier epoch within a fit
and the smaller weight decay across fits. For BUN, TDN and the two direct
controls, tied validation MAE across fits for the same architecture favors
the earlier epoch, then the smaller weight decay.

```shell
python -m scripts.reconciliation.run_bu_td_and_baselines plan
python -m scripts.reconciliation.run_bu_td_and_baselines fit --run runs/paper/batch --inputs runs/inputs.json --all --device cuda
python -m scripts.reconciliation.run_bu_td_and_baselines select --run runs/paper/batch
```

The learned HYB workflow has 1,944 fits. Run all 36 groups in each phase,
then freeze that phase. Anchors fit on CPU, and residual corrections fit
using CUDA. The following commands use Bash.

```bash
set -e
python -m scripts.reconciliation.hyb_family.train prepare --run runs/paper/learned_hyb --inputs runs/inputs.json
for index in $(python -m scripts.reconciliation.hyb_family.train indices); do
  python -m scripts.reconciliation.hyb_family.train group --run runs/paper/learned_hyb --phase anchor --index "$index"
done
python -m scripts.reconciliation.hyb_family.train freeze --run runs/paper/learned_hyb --phase anchor
for index in $(python -m scripts.reconciliation.hyb_family.train indices); do
  python -m scripts.reconciliation.hyb_family.train group --run runs/paper/learned_hyb --phase residual --index "$index"
done
python -m scripts.reconciliation.hyb_family.train freeze --run runs/paper/learned_hyb --phase residual
```

Review `runs/paper/batch/selection.json` and
`runs/paper/learned_hyb/validation.csv` and `selection.json`.
The HYB selection includes checkpoints, fixed penalties and budget feasibility.
Compute the learned selection hash for the test preflight.

```shell
python -c "from pathlib import Path; from hashlib import sha256; print(sha256(Path('runs/paper/learned_hyb/selection.json').read_bytes()).hexdigest())"
python -m scripts.reconciliation.hyb_family.evaluate preflight --run runs/paper/learned_hyb --selection-sha256 REVIEWED_SHA256
python -m scripts.reconciliation.freeze_selections --run runs/paper
```

## 3. Score the frozen selections

Once both selections are frozen, score the two workflows on the same test
windows. A test receipt claims each batch unit before scoring. Learned HYB
claims the complete matrix before scoring. An interrupted test retains its
claim. A repeated batch command skips completed units.

```shell
python -m scripts.reconciliation.run_bu_td_and_baselines evaluate --run runs/paper/batch --all --device cuda --confirm-selection-frozen
python -m scripts.reconciliation.hyb_family.evaluate evaluate --run runs/paper/learned_hyb --confirm-selection-frozen
```

## 4. Build the paper summaries

Each method writes validation candidates, test outputs and inference timings
under its name in `runs/paper/methods/`. The `batch/` and `learned_hyb/`
folders hold the workflow receipts and shared HYB inputs. Use a fresh paper run
directory when changing a method's `config.json`.

The analysis writes CSVs, LaTeX tables and PDF figures to
`runs/paper/analysis/metrics/`, `tables/` and `figures/`.

```shell
python -m scripts.analysis.collect_metrics accuracy --run runs/paper
python -m scripts.analysis.render_tables accuracy --run runs/paper
python -m scripts.analysis.render_figures --run runs/paper
```

`runs/paper/analysis/metrics/` contains seed and setting metrics, the 19-method mean
ranks, the paired anchor and direct-map comparisons, and the HYBN accuracy and
coherence curves. The main accuracy table and ranking use HYBN at zero penalty.
The budget summaries include the validation and test feasibility counts.
Both-metric improvements count settings in the anchor and baseline comparisons
and paired fits in the HYBN curves.
Both comparison workflows average per-seed metrics before computing
setting-level relative reductions. The HYBN curves instead average paired
seed-level changes versus the corresponding zero-penalty result.

For deployment costs, run the timing commands after scoring. The timing
routine warms up with three full passes and measures seven full passes at
batch size up to 128. It uses one host thread and excludes file reads and
checkpoint loading. Each hybrid pass includes input feature and layer
allocation computation, the learned anchor, and host/device transfers.

```shell
python -m scripts.reconciliation.run_bu_td_and_baselines timing --run runs/paper/batch --all --device cuda --methods BU BUL BUN TD TDL TDN MO-L1 MO-L2 ols wls_var wls_struct mint_shrink RF LightGBM Elasso_adapted
python -m scripts.reconciliation.hyb_family.timing --run runs/paper/learned_hyb --device cuda
python -m scripts.analysis.collect_metrics costs --run runs/paper
python -m scripts.analysis.render_tables costs --run runs/paper
```

`analysis/metrics/costs.csv` records the hardware used for new timings. HYB fitting and search
costs appear in the HYB row. HYBL and HYBN fitting and search costs cover the
residual corrections given the precomputed anchor. Use an NVIDIA L40S
for a hardware-matched GPU measurement. The timings and fitting costs reflect
your device and runtime. Completed timing entries resume on matching device and hardware. For a new
hardware measurement, use a separate run.
