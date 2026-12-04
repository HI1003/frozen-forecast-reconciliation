"""Freeze both validation workflows and summarize the paper's scored runs."""

import argparse
import csv
from collections import defaultdict
from itertools import product
import math
from pathlib import Path
from statistics import mean, median

from scipy.stats import rankdata

from scripts.reconciliation import protocol as P, storage as A
from scripts.reconciliation.joint import freeze, require_joint
from scripts.reconciliation.learned_hyb.support import write_csv
from src.reconciliation.strategies.registry import HEAD_NAMES

ACCURACY = ('wape_pct', 'smase')
METRICS = ('mae', *ACCURACY, 'coherence_nmae_pct')
METHODS = (*P.METHODS, 'HYB', 'HYBL', 'HYBN')

SETTINGS = [(d, b, h) for d, b in product(P.DATASETS, P.BASES) for h in P.LEADS[d]]


def setting(row):
    return row['dataset'], row['base'], int(row['lead'])


def csv_rows(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def average_settings(rows, methods, seed_counts):
    expected = {(*s, m) for s, m in product(SETTINGS, methods)}
    groups = defaultdict(dict)
    for row in rows:
        key = (*setting(row), row['method'])
        seed = int(row['seed'])
        if key not in expected or seed in groups[key]:
            raise ValueError(f'Unexpected or duplicate result: {key}, seed {seed}')
        metrics = {m: float(row[m]) for m in METRICS}
        if any(v < 0 or not math.isfinite(v) for v in metrics.values()):
            raise ValueError(f'Invalid test metrics: {key}')
        groups[key][seed] = metrics
    if set(groups) != expected:
        raise ValueError('Incomplete paper test matrix')
    for key, seeds in groups.items():
        if set(seeds) != set(seed_counts[key[-1]]):
            raise ValueError(f'Incomplete seed coverage: {key}')
    return {key: {m: mean(r[m] for r in seeds.values()) for m in METRICS}
            for key, seeds in groups.items()}


def mean_ranks(main):
    ranks = {(metric, method): [] for metric, method in product(ACCURACY, METHODS)}
    wins = dict.fromkeys(ranks, 0)
    for s, metric in product(SETTINGS, ACCURACY):
        values = [main[(*s, method)][metric] for method in METHODS]
        best = min(values)
        for method, value, rank in zip(METHODS, values, rankdata(values, method='average'), strict=True):
            ranks[metric, method].append(float(rank))
            wins[metric, method] += value == best
    return [dict(method=method, **{metric: mean(ranks[metric, method]) for metric in ACCURACY},
                 wape_best_settings=wins['wape_pct', method], smase_best_settings=wins['smase', method])
            for method in sorted(METHODS, key=lambda m: mean(ranks['wape_pct', m]))]


def comparisons(rows):
    anchors = {'BUL': 'BU', 'BUN': 'BU', 'TDL': 'TD', 'TDN': 'TD', 'HYBL': 'HYB', 'HYBN': 'HYB'}
    pairs = [(m, 'base') for m in HEAD_NAMES] + list(anchors.items())
    pairs += [('HYB', 'equal'), ('HYB', 'BU'), ('BUN', 'bottom_mlp_plain'), ('TDN', 'td_features_mlp_plain')]
    pairs += [('BUN', m) for m in METHODS if m not in HEAD_NAMES and m != 'base']
    out = []
    for s, (method, reference) in product(SETTINGS, pairs):
        candidate, ref = rows[(*s, method)], rows[(*s, reference)]
        out.append(dict(dataset=s[0], base=s[1], lead=s[2], method=method, reference=reference,
                        both_lower=all(candidate[m] < ref[m] for m in ACCURACY),
                        **{m: 100*(1-candidate[m]/ref[m]) if ref[m] > 0 else None for m in ACCURACY}))
    return out


def reduction_summary(rows):
    cohorts = defaultdict(list)
    for row in rows:
        for dataset in (row['dataset'], 'all'):
            cohorts[dataset, row['method'], row['reference']].append(row)
    return [
        dict(dataset=d, method=method, reference=ref, settings=len(values),
             both_lower=sum(r['both_lower'] for r in values),
             **{m: mean(r[m] for r in values) if all(r[m] is not None for r in values) else None
                for m in ACCURACY})
        for (d, method, ref), values in cohorts.items()
    ]


def scored_rows(root):
    require_joint(root)
    batch, hybrid = root/'batch', root/'learned_hyb'
    test = hybrid/'test'
    manifest = A.read(test/'manifest.json')
    if (manifest['test_used'] is not True
            or manifest['selection_sha256'] != A.sha(hybrid/'selection.json')
            or manifest['test_started_sha256'] != A.sha(hybrid/'test.started.json')
            or manifest['preflight_sha256'] != A.sha(hybrid/'test.preflight.json')):
        raise ValueError('Learned HYB scoring is incomplete or changed')
    for name, digest in manifest['files'].items():
        if A.sha(test/name) != digest:
            raise ValueError(f'Changed learned HYB output: {name}')
    units = A.frozen_units(batch)
    rows, season_levels = [], []
    for unit in units:
        path = batch/'test'/P.unit_id(unit)
        score = A.scored_unit(path, unit)
        window = manifest['windows'][unit['dataset']]
        if (score['origins_sha256'] != window['origin_indices_sha256']
                or score['n_origins'] != window['origins']):
            raise ValueError('Batch results differ from the frozen unit or test windows')
        level = score['level_metrics']['all']
        rows.append(dict(unit, mae=score['mae'], wape_pct=level['wape'],
                         smase=level['mase'], coherence_nmae_pct=score['coherence_nmae_pct']))
        for label, values in score['level_metrics'].items():
            season_levels.append(dict(unit, level=label, **values))

    points = csv_rows(test/'by_seed.csv')
    for row in points:
        if int(row['origins']) != manifest['windows'][row['dataset']]['origins']:
            raise ValueError('Learned HYB origin count changed')
        seed, cell = int(row['seed']), setting(row)
        if (row['strategy'] in HEAD_NAMES and cell in SETTINGS and seed in P.SEEDS):
            rows.append(dict(row, method=row['strategy']))
    equal = [dict(r, method='equal', seed=42) for r in csv_rows(test/'references.csv') if r['reference']=='equal']
    controls = ('bottom_mlp_plain', 'td_features_mlp_plain', 'equal')
    seeds = {m: P.SEEDS for m in (*METHODS, *controls)}
    seeds.update({m: (42,) for m in (*P.FIXED, 'Elasso_adapted', 'equal')})
    averaged = average_settings([*rows, *equal], (*METHODS, *controls), seeds)
    main = {key: row for key, row in averaged.items() if key[-1] in METHODS}
    contrasts = comparisons(averaged)
    tradeoffs = [r for r in csv_rows(test/'summary.csv') if r['head']=='HYBN']
    for row in tradeoffs:
        for metric in ('mae', *ACCURACY):
            row[f'{metric}_reduction_pct'] = -float(row[f'{metric}_change_pct'])
    return {
        'accuracy_by_seed.csv': rows,
        'accuracy_by_setting.csv': [dict(dataset=d, base=b, lead=h, method=m, **main[d,b,h,m])
                                    for d,b,h,m in main],
        'batch_metrics_by_level.csv': season_levels,
        'mean_ranks.csv': mean_ranks(main),
        'reductions_by_setting.csv': contrasts,
        'mean_reductions.csv': reduction_summary(contrasts),
        'hybn_accuracy_coherence.csv': tradeoffs,
    }


def costs(root):
    from scripts.reconciliation.learned_hyb import run as training
    from scripts.reconciliation.learned_hyb.evaluate import ANCHOR

    main_hyb = (ANCHOR, ('HYBL', 'standard', '0'), ('HYBN', 'fixed', '0'))

    require_joint(root)
    batch, hybrid = root/'batch', root/'learned_hyb'
    training.RUN = hybrid
    selected = A.frozen_units(batch)
    learned = A.read(hybrid/'selection.json')
    observed = defaultdict(list)
    for unit in selected:
        if unit['method'] in METHODS and unit['method'] != 'base':
            row = A.read(batch/'test'/P.unit_id(unit)/'timing.json')
            if row['unit'] != unit:
                raise ValueError('Changed batch timing unit')
            observed[unit['dataset'], unit['method']].append(row)
    for row in learned['rows']:
        unit = row['unit']
        d, b, h = setting(unit)
        method, seed = unit['head'], unit['seed']
        if (method, unit['mode'], unit['value']) in main_hyb:
            result = A.read(hybrid/f'timing/{d}-{b}-h{h}-{seed}-{method}.json')
            if result['unit'] != unit:
                raise ValueError('Changed learned HYB timing unit')
            observed[d, method].append(result)

    def seconds(info):
        return next((info[k] for k in ('fit_seconds', 'train_s', 'preparation_seconds') if k in info), None)

    fits, searches = defaultdict(list), defaultdict(list)
    fit_devices, search_devices = defaultdict(set), defaultdict(set)
    for unit in selected:
        candidate = A.candidate_record(batch, unit)
        value = seconds(candidate['info'])
        if value is not None:
            key = unit['dataset'], unit['method']
            fits[key].append(value)
            fit_devices[key].add(candidate['device'])
    for unit in P.core_grid():
        if unit['kind'] not in ('fixed',) and unit['method'] in METHODS:
            candidate = A.candidate_record(batch, unit)
            elapsed = seconds(candidate['info'])
            if elapsed is None or not math.isfinite(elapsed) or elapsed < 0:
                raise ValueError(f'Missing or invalid fitting time: {unit}')
            key = unit['dataset'], unit['method']
            searches[key].append(elapsed)
            search_devices[key].add(candidate['device'])
    inputs = A.read(hybrid/'inputs.json')
    for row in learned['rows']:
        unit = row['unit']
        if (unit['head'], unit['mode'], unit['value']) not in main_hyb:
            continue
        key = training.cell_id(unit)
        k = unit['dataset'], unit['head']
        candidates = training.units(key, unit['seed'], unit['head'], unit['mode'], unit['value'])
        receipts = [training.receipt(u, inputs['inputs'][key], row['anchor_sha256']) for u in candidates]
        chosen = receipts[candidates.index(unit)]
        searches[k].extend(r['seconds'] for r in receipts)
        search_devices[k].update(r['runtime']['device'] for r in receipts)
        fits[k].append(chosen['seconds'])
        fit_devices[k].add(chosen['runtime']['device'])

    out = []
    for (dataset, method), times in observed.items():
        devices = {(row['device'], row['hardware']) for row in times}
        if len(devices) != 1:
            raise ValueError('A method/dataset timing group mixes hardware')
        if any((r['warmups'], r['repeats'], r['batch_size'], r['threads']) != (3,7,128,1)
               for r in times):
            raise ValueError('Timing protocol changed')
        device, hardware = devices.pop()
        key = dataset, method
        out.append(dict(dataset=dataset, method=method, device=device, hardware=hardware,
                        settings_and_seeds=len(times), fit_devices=', '.join(sorted(fit_devices[key])),
                        search_devices=', '.join(sorted(search_devices[key])),
                        fit_seconds=median(fits[key]) if fits[key] else None,
                        search_hours=sum(searches[key])/3600 if searches[key] else None,
                        inference_us_per_origin=1000*median(r['median_ms_per_origin'] for r in times)))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('freeze', 'accuracy', 'costs'))
    parser.add_argument('--run', type=Path, default=P.ROOT/'runs/paper')
    args = parser.parse_args()
    root = args.run.resolve()
    if root == P.ROOT/'runs' or not root.is_relative_to(P.ROOT/'runs'):
        parser.error('--run must be a paper run directory under runs')
    if args.action == 'freeze':
        freeze(root)
    elif args.action == 'accuracy':
        for name, rows in scored_rows(root).items():
            write_csv(root/'report'/name, rows)
    else:
        write_csv(root/'report/costs.csv', costs(root))


if __name__ == '__main__':
    main()
