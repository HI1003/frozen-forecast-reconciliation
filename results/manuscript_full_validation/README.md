# Current manuscript results

Table 2 and Figures 2–3 combine the original non-hybrid metrics from `../metrics/all_level_metrics.csv` with the HYB, HYBL and unpenalized HYBN rows in `test_by_seed.csv`. Within each setting, the three seed-specific metrics are averaged. Figure 4 uses the retained BU and TD direct–residual contrasts. Figures 5–6 summarize matched base, lead and seed changes relative to HYBN at zero penalty. Each dataset-level mean covers 18 such combinations. Earlier exploration of the learned HYB design followed inspection of results from the same test windows. In the reported run, the design was fixed and checkpoint, weight decay, fixed penalty and budget-model choices were made on the full validation segment before scoring.

## Learned hybrid workflow

The frozen base forecast caches and chronological split are shared across methods. Each lead-specific HYB computes four proportional bottom-level allocations. Its network uses untruncated node forecasts and log ratios of clipped direct aggregates to clipped sums of bottom descendants. For each aggregate, the same offset is added to the numerator and denominator. The offset is the larger of `1e-8` and `0.001` times the training median of that clipped aggregate forecast. Input means and standard deviations are fit on training origins. Standard deviations below `1e-8` are replaced by one.

The shared branch has 32 tanh units and four shared logits. A per-bottom-series logit preference and a local adjustment are added before softmax. The local branch has eight tanh units and receives the shared hidden vector, the series' standardized bottom forecast, and its three ancestor log-ratio features. Its four output logits are centered across bottom series. This architecture has 2,464 fitted parameters on Walmart and 6,652 on GEFCom2017F. The selected HYB anchor is frozen while HYBL and HYBN are fitted. All checkpoints and regularization choices use the complete validation segment. `protocol.json` records the fixed penalty grid, six budgets, validation rules and run classification.

The historical label `HYBN-eps0.5` and current label `HYBN-eps0.50` both specify a 0.50% budget. Their fitted configurations belong to different experimental runs.

## Computing costs

`cost_en.tex` and `cost_zh.tex` retain the displayed Table 3. The non-hybrid fitting/search and CPU inference entries come from the [original timing evidence](../cost/native_device_timing/). HYB fitting includes validation and checkpoint saving. HYBL and HYBN fitting/search start from the precomputed HYB anchor. The HYBN fitting/search row covers zero penalty.

`l40s_summary.csv` and `l40s_timing_*.csv` retain observations for the seven GPU-timed methods. Each recorded fit used three warm-ups and seven timed full-window prediction passes, on an NVIDIA L40S-48Q with one host thread and batches of up to 128 cached origins. The median run time divided by the origin count gives the per-origin cost for a base, lead and seed. The displayed values are medians over the 18 combinations per dataset and method. Timing includes host conversions and transfers and the computation of the learned anchor for hybrid inference. Base inference, model loading and file reads are outside this timing window.
