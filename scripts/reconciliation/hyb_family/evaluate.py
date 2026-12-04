"""Evaluate the frozen full-validation selections once on the original test windows."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from scripts.reconciliation.hyb_family import train as training
from scripts.reconciliation.hyb_family.train import (
    ALL_VARIANTS, CELLS, CONFIG, FIT_COUNT, FIXED_PENALTIES, GROUPS, HYBN_CONFIG,
    PLAN, ROOT, SELECTED_COUNT, VARIANTS, WEIGHTING, Features,
    archive_path, cell_id, frozen_row, load_cell, load_checkpoint, load_data,
    locked, read, select, sha, source_hashes, units, write_csv,
)
from src.reconciliation.training.hyb_family import hierarchy, residual_model
from src.reconciliation.strategies.hyb.model import build_hyb
from scripts.reconciliation.storage import method_dir, verify_run, write as exclusive
from scripts.reconciliation.hyb_family.support import write_test_metrics
from scripts.reconciliation.freeze_selections import require_joint
from src.analysis.metrics import EPS, coherence_nmae, coherence_scale, mase_scale, seasonal_period, wape
from src.reconciliation.strategies.hybrid_allocation import LayerAllocation
from src.support.storage.forecasts import load_base_forecasts, origin_digest

ANCHOR = ('HYB', 'standard', '0')
METRICS = ('mae', 'wape_pct', 'smase', 'coherence_nmae_pct', 'relative_mae')
ACCURACY = ('mae', 'wape_pct', 'smase')


def utc_timestamp():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def seal_paths():
    names = ('selection.json', 'inputs.json', 'anchors.json', 'validation.csv')
    return {name: sha(RUN / name) for name in names} | source_hashes()


def verify_archives(inputs):
    for dataset, base in product(WEIGHTING['datasets'], WEIGHTING['bases']):
        path = archive_path(dataset, base)
        observed = dict(sha256=sha(path), metadata_sha256=sha(path.with_suffix('.meta.json')))
        expected = inputs['archives'][f'{dataset}/{base}']
        if any(expected[k] != v for k, v in observed.items()):
            raise ValueError(f'Frozen forecast archive changed for {dataset}/{base}')


def test_windows():
    windows = {}
    for dataset in WEIGHTING['datasets']:
        data = load_data(dataset, WEIGHTING)
        issue = data.origins().test
        windows[dataset] = {
            'origins': len(issue), 'first_origin': int(issue[0]), 'last_origin': int(issue[-1]),
            'origin_indices_sha256': origin_digest(issue),
        }
    return windows


def row_key(unit):
    return cell_id(unit), unit['seed'], unit['head'], unit['mode'], unit['value']


def verify_frozen_selection(selection, inputs):
    anchors = read(RUN / 'anchors.json')['rows']
    index = {row_key(r['unit']): r for r in selection['rows']}
    required = {(cell, seed, *variant) for (cell, seed), variant in product(GROUPS, ALL_VARIANTS)}
    if set(index) != required or len(index) != len(selection['rows']) or len(index) != SELECTED_COUNT:
        raise ValueError('Incomplete or duplicate frozen selection matrix')
    fit_count = sum(1 for head in ('HYB','HYBL','HYBN')
                    for _ in (method_dir(RUN, head)/'validation').rglob('result.json'))
    if fit_count != FIT_COUNT:
        raise ValueError('Unexpected number of completed candidates')
    by_lambda, budget_counts = defaultdict(list), defaultdict(list)
    for cell, seed, head, mode, value in index:
        row = index[cell, seed, head, mode, value]
        anchor = anchors[f'{cell}/{seed}']
        binding = None if head == 'HYB' else anchor['checkpoint_sha256']
        winner = frozen_row(select(units(cell, seed, head, mode, value), inputs['inputs'][cell], binding))
        if any(row[k] != v for k, v in winner.items()) or (head == 'HYB' and winner != anchor):
            raise ValueError(f'Frozen selection differs from validation candidates for {row["unit"]}')
        if not np.isfinite([row['val_mae'], row['val_coherence_pct'], row['base_mae']]).all():
            raise ValueError('Invalid validation metrics')
        if row['val_mae'] / row['base_mae'] != row['relative_mae']:
            raise ValueError('Inconsistent relative validation MAE')
        dataset = row['unit']['dataset']
        if mode == 'fixed':
            by_lambda[dataset, value].append(row['relative_mae'])
        if mode == 'budget':
            feasible = row['val_coherence_pct'] / 100 <= float(value) / 100
            if feasible != row['feasible']:
                raise ValueError('Invalid frozen budget status')
            budget_counts[dataset, value].append(feasible)
    recomputed = {
        dataset: min(FIXED_PENALTIES,
                     key=lambda value: (mean(by_lambda[dataset, value]), float(value)))
        for dataset in WEIGHTING['datasets']
    }
    observed_budget = {f'{dataset}/{value}': sum(flags) for (dataset, value), flags in budget_counts.items()}
    if selection['selected_fixed_lambda'] != recomputed or selection['budget_feasible'] != observed_budget:
        raise ValueError('Independent validation review differs from the frozen decisions')
    return index


def preflight(selection_digest):
    if START.exists() or TEST.exists() or REVIEW.exists():
        raise FileExistsError('This run already has a test preflight or outputs')
    seal = seal_paths()
    if seal['selection.json'] != selection_digest:
        raise ValueError('The reviewed validation selection SHA-256 does not match')
    selection = read(RUN / 'selection.json')
    inputs = read(RUN / 'inputs.json')
    if (selection['scope'] != 'reader_full_validation' or selection['test_used'] is not False
            or selection['run_id'] != RUN.name or selection['protocol_id'] != PLAN['id']
            or inputs['torch'] != str(torch.__version__) or inputs['source_hashes'] != source_hashes()):
        raise ValueError('Frozen validation, runtime, or implementation changed')
    for filename, label in (('inputs.json', 'inputs_sha256'), ('anchors.json', 'anchors_sha256'),
                            ('validation.csv', 'validation_sha256')):
        if seal[filename] != selection[label]:
            raise ValueError(f'Frozen {filename} changed')
    verify_frozen_selection(selection, inputs)
    verify_archives(inputs)
    representative_checks(selection, inputs)
    exclusive(REVIEW, dict(seal=seal, selection_sha256=selection_digest, windows=test_windows(),
                           archives=inputs['archives'], test_used=False, reviewed_at=utc_timestamp()))
    print('Verified validation choices, checkpoint bindings and chronological test origins.')


def feature_transform(arrays, tree):
    return Features(tree.agg_idx, tree.bottom_idx, tree.S[tree.agg_idx], arrays['ratio_epsilon'],
                    arrays['features_mean'], arrays['features_scale'])


def predict_bottom(arrays, row, features, parts):
    model = build_hyb(arrays)
    model.load_state_dict(load_checkpoint(row), strict=True)
    with torch.inference_mode():
        weights = model.eval()(features)
        torch.testing.assert_close(weights.sum(-1), torch.ones_like(weights[..., 0]), rtol=0, atol=1e-6)
        bottom = (weights * parts).sum(-1)
        if not torch.isfinite(bottom).all() or (bottom < 0).any():
            raise ValueError('Invalid frozen HYB bottom forecasts')
    return bottom


def residual_prediction(head, row, raw, bottom):
    head.load_state_dict(load_checkpoint(row), strict=True)
    with torch.inference_mode():
        return head.eval()(raw, bottom).numpy()


def representative_checks(selection, inputs):
    index = {row_key(row['unit']): row for row in selection['rows']}
    for dataset in WEIGHTING['datasets']:
        cell = next(key for key in CELLS if CELLS[key]['dataset'] == dataset)
        arrays = load_cell(cell, inputs)
        tree = hierarchy(arrays)
        seed = PLAN['seeds'][0]
        row = index[(cell, seed, *ANCHOR)]
        parts, features, raw = (torch.as_tensor(arrays[key], dtype=torch.float32)
                                for key in ('p_val', 'x_val', 'raw_val'))
        bottom = predict_bottom(arrays, row, features, parts)
        predictions = [bottom.numpy() @ arrays['S'].T]
        probe_variants = [ANCHOR, VARIANTS[0], VARIANTS[1], VARIANTS[-1]]
        for variant in probe_variants[1:]:
            row = index[(cell, seed, *variant)]
            model = residual_model(arrays, row['unit'], CONFIG, HYBN_CONFIG['residual_widths'][dataset], 'cpu')
            predictions.append(residual_prediction(model, row, raw, bottom))
        for variant, prediction in zip(probe_variants, predictions, strict=True):
            if (prediction < 0).any():
                raise ValueError('Negative reconciled forecast in the preflight')
            if variant[0] != 'HYBN':
                reconstruction = prediction[:, tree.bottom_idx] @ tree.S.T
                np.testing.assert_allclose(prediction, reconstruction, rtol=3e-6, atol=5e-5)
            expected = index[(cell, seed, *variant)]['val_mae']
            np.testing.assert_allclose(np.abs(prediction - arrays['y_val']).mean(), expected,
                                       rtol=4e-6, atol=5e-5)


def point_metrics(prediction, target, tree, seasonal, coherence, raw_mae, coherent=False):
    prediction = np.asarray(prediction, dtype=np.float64)
    if prediction.shape != target.shape or not np.isfinite(prediction).all():
        raise ValueError('Invalid shape or nonfinite forecast')
    error = np.abs(prediction - target)
    mae = float(error.mean())
    if coherent:
        reconstruction = prediction[:, tree.bottom_idx] @ tree.S.T
        np.testing.assert_allclose(prediction, reconstruction, rtol=3e-6, atol=5e-5)
    result = dict(mae=mae, relative_mae=mae/raw_mae, wape_pct=wape(error, np.abs(target)),
                  smase=float((error[:, seasonal > EPS].mean(axis=0) / seasonal[seasonal > EPS]).mean()),
                  coherence_nmae_pct=0.0 if coherent else coherence_nmae(prediction, tree, coherence))
    if not np.isfinite(list(result.values())).all():
        raise ValueError('Invalid test metrics')
    return result


def validate_window(data, issue, historical):
    horizon = data.predict_len
    if (len(issue) != historical['origins'] or origin_digest(issue) != historical['origin_indices_sha256']
            or issue[0] + 1 < data.val_end or issue[-1] + horizon >= len(data.timestamps)):
        raise ValueError(f'Test windows no longer match the original cohort for {data.name}')
    return dict(historical, horizon=horizon, first_issue=str(data.timestamps[issue[0]]),
                last_issue=str(data.timestamps[issue[-1]]), first_target=str(data.timestamps[issue[0] + 1]),
                last_target=str(data.timestamps[issue[-1] + horizon]))


def evaluate_cell(cell, arrays, raw, target, window, data, seasonal, index):
    cid = cell_id(cell)
    tree = data.hierarchy
    np.testing.assert_array_equal(arrays['S'], tree.S)
    np.testing.assert_array_equal(arrays['bottom_idx'], tree.bottom_idx)
    np.testing.assert_array_equal(arrays['origins_val'], data.origins().val)
    scale = coherence_scale(arrays['y_train'], tree)
    raw_mae = float(np.abs(raw - target).mean())
    if not np.isfinite([raw_mae, scale]).all() or min(raw_mae, scale) <= 0:
        raise ValueError(f'Invalid metric denominators for {cid}')
    parts = LayerAllocation(tree.S, tree.level_index).components(raw)
    equal = parts.mean(axis=-1) @ tree.S.T
    controls = []
    for label, pred in (('raw', raw), ('equal', equal)):
        metric = point_metrics(pred, target, tree, seasonal, scale, raw_mae, coherent=(label == 'equal'))
        controls.append(dict(cell, reference=label, origins=window['origins'], **metric))
    features = torch.as_tensor(feature_transform(arrays, tree).transform(raw), dtype=torch.float32)
    raw_tensor = torch.as_tensor(raw, dtype=torch.float32)
    parts_tensor = torch.as_tensor(parts, dtype=torch.float32)
    heads = {head: residual_model(arrays, {'head':head}, CONFIG, HYBN_CONFIG['residual_widths'][cell['dataset']], 'cpu')
             for head in ('HYBL', 'HYBN')}
    points = []
    for seed in PLAN['seeds']:
        anchor = index[(cid, seed, *ANCHOR)]
        bottom = predict_bottom(arrays, anchor, features, parts_tensor)
        for head, mode, value in ALL_VARIANTS:
            row = index[cid, seed, head, mode, value]
            prediction = (bottom.numpy().astype(np.float64) @ tree.S.T if head == 'HYB'
                          else residual_prediction(heads[head], row, raw_tensor, bottom))
            if (prediction < 0).any():
                raise ValueError(f'Negative reconciled forecast for {cid}/{head}')
            metric = point_metrics(prediction, target, tree, seasonal, scale, raw_mae, coherent=head != 'HYBN')
            target_budget = float(value) if mode == 'budget' else None
            strategy = head
            if head == 'HYBN' and mode == 'fixed' and value != '0':
                strategy = f'HYBN-lam{value}'
            if mode == 'budget':
                strategy = f'HYBN-eps{value}'
            points.append(dict(row['unit'], strategy=strategy, epoch=row['epoch'], origins=window['origins'],
                               val_feasible=row['feasible'], coherence_scale=scale,
                               feasible=None if target_budget is None else metric['coherence_nmae_pct'] <= target_budget,
                               excess_pp=None if target_budget is None else
                               max(0.0, metric['coherence_nmae_pct'] - target_budget), **metric))
    return points, controls


def summarize(points, selection):
    groups = defaultdict(list)
    baseline = {(cell_id(p), p['seed']): p for p in points if p['head'] == 'HYBN'
                and p['mode'] == 'fixed' and p['value'] == '0'}
    if len(baseline) != 36:
        raise ValueError('Incomplete lambda-zero test reference')
    for row in points:
        reference = baseline[cell_id(row), row['seed']]
        for key in ACCURACY:
            row[f'{key}_change_pct'] = 100 * (row[key] / reference[key] - 1)
        for lead in ('all', row['lead']):
            groups[row['dataset'], lead, row['head'], row['mode'], row['value']].append(row)
    summaries = []
    for (dataset, lead, head, mode, value), rows in groups.items():
        expected = 18 if lead == 'all' else 6
        if len(rows) != expected:
            raise ValueError('Unexpected test summary cohort size')
        budget = mode == 'budget'
        summaries.append(dict(dataset=dataset, lead=lead, head=head, mode=mode, value=value,
                              strategy=rows[0]['strategy'], n=expected,
                              selected_fixed_value=mode == 'fixed' and selection['selected_fixed_lambda'][dataset] == value,
                              both_lower=sum(r['wape_pct_change_pct'] < 0 and r['smase_change_pct'] < 0
                                             for r in rows),
                              val_feasible_n=sum(r['val_feasible'] for r in rows) if budget else None,
                              feasible_n=sum(r['feasible'] for r in rows) if budget else None,
                              mean_excess_pp=mean(r['excess_pp'] for r in rows) if budget else None,
                              max_excess_pp=max(r['excess_pp'] for r in rows) if budget else None,
                              **{key: mean(r[key] for r in rows) for key in
                                 (*METRICS, *(f'{m}_change_pct' for m in ACCURACY))}))
    return summaries


def evaluate():
    if START.exists() or TEST.exists():
        raise FileExistsError('Test access has already been claimed')
    require_joint(RUN.parent)
    verify_run(RUN.parent/'batch')
    pre = read(REVIEW)
    if pre['test_used'] is not False or pre['seal'] != seal_paths():
        raise ValueError('Test preflight sources changed')
    selection = read(RUN / 'selection.json')
    inputs = read(RUN / 'inputs.json')
    if inputs['torch'] != str(torch.__version__) or inputs['source_hashes'] != source_hashes():
        raise ValueError('Fit sources changed after the test preflight')
    verify_archives(inputs)
    index = {row_key(row['unit']): row for row in selection['rows']}
    run_identity = dict(run_id=RUN.name, protocol_id=PLAN['id'],
                        protocol_classification=PLAN['classification'])
    exclusive(START, dict(**run_identity, selection_sha256=pre['selection_sha256'], preflight_sha256=sha(REVIEW),
                          code_sha256=sha(Path(__file__)), started_at=utc_timestamp(),
                          scope='reader_full_validation'))
    TEST.mkdir()
    points, controls, windows, seasons = [], [], {}, {}
    for dataset, base in product(WEIGHTING['datasets'], WEIGHTING['bases']):
        data = load_data(dataset, WEIGHTING)
        leads = tuple(data.eval_steps)
        values = load_base_forecasts(archive_path(dataset, base), data, base, segments=('test',), leads=leads)
        window = validate_window(data, values['origins_test'], pre['windows'][dataset])
        if windows.setdefault(dataset, window) != window:
            raise ValueError(f'Test windows changed between bases for {dataset}')
        period = seasonal_period(data.cfg['freq'])
        seasons[dataset] = period
        seasonal = mase_scale(data.Y, data.train_end, period)
        for idx, lead in enumerate(leads):
            cell = dict(dataset=dataset, base=base, lead=lead)
            train = load_cell(cell_id(cell), inputs)
            raw, target = (values[key][:, :, idx] for key in ('yhat_test', 'ytrue_test'))
            batch, refs = evaluate_cell(cell, train, raw, target, window, data, seasonal,
                                        index)
            points.extend(batch)
            controls.extend(refs)
            print(f'Scored {cell_id(cell)} on {window["origins"]} origins ({len(points)}/{SELECTED_COUNT})', flush=True)
    if len(points) != SELECTED_COUNT or len(controls) != 24 or {row_key(p) for p in points} != set(index):
        raise ValueError('Unexpected evaluated coverage')
    summaries = summarize(points, selection)
    rows, files = write_test_metrics(RUN, points, summaries, controls)
    manifest = dict(**run_identity, split='test', scope='reader_full_validation_frozen_once', test_used=True,
                    selection_sha256=pre['selection_sha256'],
                    validation_sha256=selection['validation_sha256'], selected_configurations=len(points),
                    preflight_sha256=sha(REVIEW), test_started_sha256=sha(START), completed_at=utc_timestamp(),
                    evaluator_sha256=sha(Path(__file__)), archives=inputs['archives'],
                    origins={dataset: window['origins'] for dataset, window in windows.items()}, windows=windows,
                    origin_digest_encoding='SHA-256 of ordered little-endian int64 origin indices',
                    metrics={'mae':'mean absolute error across all nodes and test origins in original units',
                             'wape_pct':'100 times all-node absolute error divided by the absolute target sum',
                             'smase':'mean of per-node MAEs divided by training seasonal-naive MAE',
                             'coherence_nmae_pct':'100 times mean absolute aggregate discrepancy divided by the training aggregate target scale',
                             'aggregation':'mean of per-fit metrics; paired changes against the same cell and seed at lambda=0',
                             'seasonal_periods':seasons},
                    selected_fixed_lambda=selection['selected_fixed_lambda'],
                    runtime={'torch':str(torch.__version__), 'device':'cpu', 'threads':torch.get_num_threads()},
                    rows=rows, files=files)
    exclusive(TEST/'manifest.json', manifest)
    print(f'Test complete; {len(points)} selected configurations and {len(controls)} reference rows archived.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('preflight', 'evaluate'))
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--selection-sha256', help='SHA-256 of the reviewed reader selection.json')
    parser.add_argument('--confirm-selection-frozen', action='store_true')
    args = parser.parse_args()
    RUN = args.run.resolve()
    if RUN.name != 'learned_hyb' or not RUN.is_relative_to(ROOT / 'runs'):
        parser.error('--run must be a learned_hyb subdirectory under runs')
    if args.phase == 'preflight' and not args.selection_sha256:
        parser.error('--selection-sha256 is required for preflight')
    if args.phase == 'evaluate' and not args.confirm_selection_frozen:
        parser.error('--confirm-selection-frozen is required for evaluation')
    training.RUN = RUN
    TEST = RUN / 'test'
    START = RUN / 'test.started.json'
    REVIEW = RUN / 'test.preflight.json'
    torch.set_num_threads(2)
    with locked(RUN / 'run.lock'):
        if args.phase == 'preflight':
            preflight(args.selection_sha256)
        else:
            evaluate()
