"""Prepare frozen inputs, fit on train, and freeze the full-validation winners."""

import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean
import sys
from time import monotonic

import numpy as np
import torch

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[2]
sys.path.insert(0, str(ROOT))

from src.reconciliation.training.hyb_family import fit_anchor, fit_residual, rank
from scripts.reconciliation.storage import method_dir
from src.reconciliation.strategies.hyb.model import build_hyb
from scripts.reconciliation.hyb_family.support import atomic_file, cell_id, cells, load_data, load_pair, locked, read, result_record, sha, write, write_csv, write_torch
from src.reconciliation.settings import strategy_settings
from src.reconciliation.strategies.hybrid_weighting import Features
from src.reconciliation.strategies.hybrid_allocation import LEVELS, LayerAllocation

CODE = RUN
PLAN_PATH = ROOT / 'configs/reconciliation/hyb_training.json'
INPUT_SPEC_PATH = ROOT / 'configs/reconciliation/hyb_inputs.json'
PLAN = read(PLAN_PATH)
WEIGHTING = read(INPUT_SPEC_PATH)
CELLS = {cell_id(cell): cell for cell in cells(WEIGHTING)}
GROUPS = list(product(CELLS, PLAN['seeds']))
CONFIG = PLAN['optimizer']
METHOD_CONFIGS = {method: strategy_settings(method) for method in ('HYB', 'HYBL', 'HYBN')}
HYBN_CONFIG = METHOD_CONFIGS['HYBN']
FIXED_PENALTIES = HYBN_CONFIG['fixed_penalties']
VARIANTS = ([('HYBL', 'standard', '0')]
            + [('HYBN', 'fixed', v) for v in FIXED_PENALTIES]
            + [('HYBN', 'budget', v) for v in HYBN_CONFIG['budget_percent']])
THREADS = {'walmart': 2, 'gefcom2017f': 1}
ANCHOR_PARAMETERS = {'walmart': 2464, 'gefcom2017f': 6652}

ALL_VARIANTS = [('HYB', 'standard', '0'), *VARIANTS]
SELECTED_COUNT = len(GROUPS) * len(ALL_VARIANTS)
FIT_COUNT = len(GROUPS) * sum(len(METHOD_CONFIGS[head]['weight_decays']) for head, _, _ in ALL_VARIANTS)
if '0' not in FIXED_PENALTIES:
    raise ValueError('HYBN requires a lambda-zero candidate for the paper comparison')


def archive_path(dataset, base):
    return Path(read(RUN / 'inputs.json')['archives'][f'{dataset}/{base}']['path'])


def source_hashes():
    paths = [PLAN_PATH, *CODE.glob('*.py'), INPUT_SPEC_PATH,
             *ROOT.glob('src/**/*.py'), *ROOT.glob('src/**/config.json'), *ROOT.glob('configs/data/*.yaml'),
             *ROOT.glob('configs/**/*.json'),
             ROOT / 'scripts/reconciliation/freeze_selections.py',
             ROOT / 'scripts/reconciliation/storage.py',
             ROOT / 'scripts/reconciliation/protocol.py']
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(set(paths))}


def load_arrays(path, digest):
    if sha(path) != digest:
        raise ValueError(f'Changed array file: {path}')
    with np.load(path, allow_pickle=False) as blob:
        return dict(blob)


def save_arrays(path, **values):
    with atomic_file(path) as file:
        np.savez(file, **values)
    return sha(path)


def load_cell(key, manifest):
    return load_arrays(RUN / 'inputs' / (key + '.npz'), manifest['inputs'][key])


def prepare(mapping_path):
    mapping = read(mapping_path)
    if set(mapping) != {f'{d}/{b}' for d in WEIGHTING['datasets'] for b in WEIGHTING['bases']}:
        raise ValueError('Expected one generated forecast archive for each dataset/base pair')
    sources = source_hashes()
    if (RUN / 'inputs.json').exists() or (RUN / 'inputs').exists():
        raise FileExistsError('Prepare requires a new run directory')
    inputs, archives, validation_origins = {}, {}, {}
    for dataset, settings in WEIGHTING['datasets'].items():
        data = load_data(dataset, WEIGHTING)
        tree = data.hierarchy
        allocation = LayerAllocation(tree.S, tree.level_index)
        codes = np.empty(tree.n, dtype=np.int8)
        for i, level in enumerate(LEVELS):
            codes[tree.level_index[level]] = i
        for base in WEIGHTING['bases']:
            key = f'{dataset}/{base}'
            path = (mapping_path.parent / mapping[key]).resolve(strict=True)
            if path.suffix != '.npz':
                raise ValueError(f'Expected a generated .npz forecast archive: {path}')
            archives[key] = dict(path=str(path), sha256=sha(path),
                                 metadata_sha256=sha(path.with_suffix('.meta.json')))
            _, arrays = load_pair(path, data, base, settings['leads'])
            validation_origins[key] = len(arrays['origins_val'])
            for index, lead in enumerate(settings['leads']):
                cell = f'{key}/h{lead:02d}'
                raw = {split: arrays[f'yhat_{split}'][:, :, index].copy() for split in ('train', 'val')}
                target = {split: arrays[f'ytrue_{split}'][:, :, index] for split in raw}
                features = Features.fit(raw['train'], tree, WEIGHTING['features'])
                values = dict(S=tree.S, bottom_idx=tree.bottom_idx, node_names=np.asarray(tree.node_names),
                              level_codes=codes, features_mean=features.mean,
                              features_scale=features.scale, ratio_epsilon=features.epsilon)
                for split in raw:
                    values.update({f'raw_{split}': raw[split], f'y_{split}': target[split],
                                   f'x_{split}': features.transform(raw[split]),
                                   f'p_{split}': allocation.components(raw[split]),
                                   f'origins_{split}': arrays[f'origins_{split}']})
                inputs[cell] = save_arrays(RUN / 'inputs' / (cell + '.npz'), **values)
            print(f'Verified frozen cache {key}; validation origins={validation_origins[key]}', flush=True)
    write(RUN / 'inputs.json', dict(source_hashes=sources, inputs=inputs, archives=archives,
                                   validation_origins=validation_origins, torch=str(torch.__version__)))


def candidate(unit):
    return (method_dir(RUN, unit['head']) / 'validation' / cell_id(unit) / str(unit['seed'])
            / unit['mode'] / unit['value'] / str(METHOD_CONFIGS[unit['head']]['weight_decays'].index(unit['decay'])))


def receipt(unit, input_digest, binding):
    path = candidate(unit)
    row = result_record(path)
    if row['unit'] != unit or row['inputs_sha256'] != input_digest or row['anchor_sha256'] != binding:
        raise ValueError(f'Candidate provenance mismatch: {path}')
    return row


def fit_candidate(unit, input_digest, binding, fit):
    path = candidate(unit)
    with locked(path / '.lock'):
        if (path / 'result.json').exists():
            return receipt(unit, input_digest, binding)
        if (path / 'checkpoint.pt').exists():
            raise FileExistsError(f'Interrupted candidate: {path}')
        start = monotonic()
        state, metrics = fit()
        runtime = dict(torch=str(torch.__version__), threads=torch.get_num_threads(),
                       deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                       device='cpu' if binding is None else torch.cuda.get_device_name())
        write_torch(path / 'checkpoint.pt', state)
        fit_seconds = monotonic() - start
        write(path / 'result.json', dict(metrics, unit=unit, anchor_sha256=binding,
                                        inputs_sha256=input_digest, seconds=fit_seconds,
                                        runtime=runtime,
                                        files={'checkpoint.pt': sha(path / 'checkpoint.pt')}))
        print(cell_id(unit), unit['seed'], unit['head'], unit['mode'], unit['value'],
              unit['decay'], 'epoch', metrics['epoch'], 'of', metrics['epochs'], flush=True)
        return receipt(unit, input_digest, binding)


def select(units, input_digest, binding):
    return min((receipt(unit, input_digest, binding) for unit in units),
               key=lambda row: (*rank(row['unit'], row['val_mae'], row['val_coherence_pct']),
                                row['epoch'], row['unit']['decay']))


def frozen_row(row):
    path = candidate(row['unit'])
    return {key: row[key] for key in ('unit', 'epoch', 'epochs', 'val_mae', 'val_coherence_pct',
                                     'feasible', 'anchor_sha256')} | {
        'checkpoint': (path / 'checkpoint.pt').relative_to(RUN.parent).as_posix(),
        'checkpoint_sha256': row['files']['checkpoint.pt'],
        'receipt_sha256': sha(path / 'result.json'),
    }


def units(key, seed, head, mode, value):
    return [dict(CELLS[key], seed=seed, head=head, mode=mode, value=value, decay=decay)
            for decay in METHOD_CONFIGS[head]['weight_decays']]


def load_checkpoint(row):
    path = RUN.parent / row['checkpoint']
    if sha(path) != row['checkpoint_sha256'] or sha(path.parent / 'result.json') != row['receipt_sha256']:
        raise ValueError(f'Frozen checkpoint or receipt changed: {path}')
    return torch.load(path, map_location='cpu', weights_only=True)


def anchor_predictions(arrays, row):
    model = build_hyb(arrays)
    model.load_state_dict(load_checkpoint(row), strict=True)
    model.eval()
    outputs = {}
    with torch.inference_mode():
        for split in ('train', 'val'):
            x = torch.as_tensor(arrays[f'x_{split}'], dtype=torch.float32)
            parts = torch.as_tensor(arrays[f'p_{split}'], dtype=torch.float32)
            output = torch.cat([(model(xi) * pi).sum(-1)
                                for xi, pi in zip(x.split(1024), parts.split(1024), strict=True)])
            if not torch.isfinite(output).all() or (output < 0).any():
                raise ValueError('Invalid bottom-level anchor')
            outputs[split] = output.numpy()
    return outputs


def one_group(phase, index):
    key, seed = GROUPS[index]
    manifest = read(RUN / 'inputs.json')
    arrays = load_cell(key, manifest)
    dataset = CELLS[key]['dataset']
    input_digest = manifest['inputs'][key]
    if manifest['torch'] != str(torch.__version__) or manifest['source_hashes'] != source_hashes():
        raise ValueError('Runtime or code changed since input preparation')
    torch.use_deterministic_algorithms(False)
    if phase == 'anchor':
        for unit in units(key, seed, 'HYB', 'standard', '0'):
            fit_candidate(unit, input_digest, None,
                          lambda: fit_anchor(build_hyb, arrays, seed, unit['decay'], CONFIG,
                                             THREADS[dataset], ANCHOR_PARAMETERS[dataset]))
        return
    torch.set_num_threads(2)
    anchors = read(RUN / 'anchors.json')
    if anchors['inputs_sha256'] != sha(RUN / 'inputs.json'):
        raise ValueError('Frozen anchor selection belongs to different inputs')
    selected = anchors['rows'][f'{key}/{seed}']
    anchor = anchor_predictions(arrays, selected)
    binding = selected['checkpoint_sha256']
    for head, mode, value in VARIANTS:
        for unit in units(key, seed, head, mode, value):
            fit_candidate(unit, input_digest, binding,
                          lambda: fit_residual(arrays, anchor, unit, CONFIG,
                                               HYBN_CONFIG['residual_widths'][dataset], HYBN_CONFIG['controller']))


def freeze(phase):
    manifest = read(RUN / 'inputs.json')
    if manifest['source_hashes'] != source_hashes():
        raise ValueError('Frozen code or protocol changed since input preparation')
    input_hash = sha(RUN / 'inputs.json')
    path = RUN / ('anchors.json' if phase == 'anchor' else 'selection.json')
    if path.exists():
        raise FileExistsError(f'Already frozen: {path}')
    if phase == 'anchor':
        selected = {f'{key}/{seed}': frozen_row(select(
            units(key, seed, 'HYB', 'standard', '0'), manifest['inputs'][key], None))
                    for key, seed in GROUPS}
        write(RUN / 'anchors.json', dict(inputs_sha256=input_hash, rows=selected))
        print('Full validation selected all 36 HYB anchors', flush=True)
        return
    anchors_path = RUN / 'anchors.json'
    anchors = read(anchors_path)
    if anchors['inputs_sha256'] != input_hash:
        raise ValueError('Frozen anchors do not bind the full-validation inputs')
    rows = []
    for key, cell in CELLS.items():
        arrays = load_cell(key, manifest)
        base_mae = float(np.abs(arrays['raw_val'] - arrays['y_val']).mean())
        equal = arrays['p_val'].mean(axis=-1) @ arrays['S'].T
        equal_mae = float(np.abs(equal - arrays['y_val']).mean())
        if not np.isfinite([base_mae, equal_mae]).all() or base_mae <= 0 or equal_mae <= 0:
            raise ValueError(f'Invalid full-validation reference: {key}')
        for seed in PLAN['seeds']:
            anchor = anchors['rows'][f'{key}/{seed}']
            selected = [anchor] + [frozen_row(select(
                units(key, seed, head, mode, value), manifest['inputs'][key], anchor['checkpoint_sha256']))
                                  for head, mode, value in VARIANTS]
            for row in selected:
                rows.append(dict(row, base_mae=base_mae, equal_mae=equal_mae,
                                 relative_mae=row['val_mae'] / base_mae,
                                 validation_origins=len(arrays['origins_val'])))
    fixed, budgets = defaultdict(list), defaultdict(list)
    for row in rows:
        unit = row['unit']
        cohort = unit['dataset'], unit['value']
        if unit['mode'] == 'fixed':
            fixed[cohort].append(row['relative_mae'])
        elif unit['mode'] == 'budget':
            budgets[cohort].append(row['feasible'])
    if len(rows) != SELECTED_COUNT or any(len(values) != 18 for values in (*fixed.values(), *budgets.values())):
        raise ValueError('Full-validation selection coverage differs')
    dataset_lambda = {dataset: min(FIXED_PENALTIES,
                                  key=lambda value: (mean(fixed[dataset, value]), float(value)))
                      for dataset in WEIGHTING['datasets']}
    validation_path = RUN / 'validation.csv'
    write_csv(validation_path, [r['unit'] | {k: r[k] for k in (
        'epoch', 'epochs', 'val_mae', 'val_coherence_pct', 'feasible', 'base_mae', 'equal_mae',
        'relative_mae', 'validation_origins')} for r in rows])
    write(RUN / 'selection.json', dict(run_id=RUN.name, protocol_id=PLAN['id'],
                                      protocol_classification=PLAN['classification'],
                                      scope='reader_full_validation',
                                      test_used=False, inputs_sha256=input_hash, anchors_sha256=sha(anchors_path),
                                      validation_sha256=sha(validation_path), selected_fixed_lambda=dataset_lambda,
                                      budget_feasible={f'{key}/{value}': sum(flags)
                                                       for (key, value), flags in budgets.items()},
                                      rows=rows))
    print('Full validation selections and report frozen', flush=True)


def require_unscored():
    if (RUN / 'test.started.json').exists() or (RUN / 'test.preflight.json').exists():
        raise RuntimeError('Fitting and selection are closed once test preflight is frozen')


def main():
    global RUN
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'group', 'freeze', 'indices', 'check'))
    parser.add_argument('--run', type=Path)
    parser.add_argument('--inputs', type=Path, help='Dataset/base to generated forecast NPZ mapping')
    parser.add_argument('--phase', choices=('anchor', 'residual'))
    parser.add_argument('--index', type=int)
    args = parser.parse_args()
    if args.action in ('prepare', 'group', 'freeze') and args.run is None:
        parser.error('--run is required for prepare, group and freeze')
    if args.action == 'prepare' and args.inputs is None:
        parser.error('--inputs is required for prepare')
    if args.action in ('group', 'freeze') and args.phase is None:
        parser.error('--phase is required for group and freeze')
    if args.action == 'group' and (args.index is None or not 0 <= args.index < len(GROUPS)):
        parser.error(f'--index must be between 0 and {len(GROUPS)-1}')
    if args.action == 'group' and args.phase == 'residual' and not torch.cuda.is_available():
        parser.error('residual fitting requires CUDA')
    if args.run is not None:
        RUN = args.run.resolve()
        if RUN == ROOT / 'runs' or not RUN.is_relative_to(ROOT / 'runs'):
            parser.error('--run must be under the repository runs directory')
    if args.action == 'prepare':
        with locked(RUN / 'run.lock'):
            require_unscored()
            prepare(args.inputs.resolve(strict=True))
    elif args.action == 'indices':
        print(*range(len(GROUPS)), sep='\n')
    elif args.action == 'check':
        from src.reconciliation.training.hybrid_weighting import EarlyStop
        unit = {'mode': 'budget', 'value': '0.05'}
        if not (rank(unit, 10, 0.05) < rank(unit, 1, 0.06) < rank(unit, 0, 0.07)):
            raise ValueError('The budget selection did not prioritize feasibility and excess')
        stop = EarlyStop(30)
        model = torch.nn.Linear(1, 1)
        for epoch in range(1, 32):
            stop.observe(epoch, 1.0, model)
        if (stop.best_epoch, stop.stop_epoch) != (1, 31):
            raise ValueError('Early stopping does not retain the first tie and stop after 30 epochs')
        print(f'Verified candidate matrix ({FIT_COUNT:,} fits), patience and budget ordering')
    else:
        with locked(RUN / 'run.lock'):
            require_unscored()
            if args.action == 'group':
                one_group(args.phase, args.index)
            else:
                freeze(args.phase)


if __name__ == '__main__':
    main()
