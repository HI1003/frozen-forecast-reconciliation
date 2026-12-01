"""Rebuild the current manuscript's Table 2 and results figures on CPU."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfile
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.analysis.render_accuracy_tables import table
from scripts.analysis.figures import render_dynamic_hyb_coherence as coherence
from scripts.analysis.figures import render_full_validation_figures as figures

SOURCE = ROOT / 'results/manuscript_full_validation'
KEY = ['dataset', 'base', 'step', 'method']
METRICS = ['wape', 'mase', 'coh_nmae']
HYBRID = {'HYB', 'HYBL', 'HYBN'}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def rebuild(output):
    for name, expected in read_json(SOURCE / 'SHA256.json').items():
        if digest(ROOT / name) != expected:
            raise ValueError(f'Manuscript source changed: {name}')
    test = read_json(SOURCE / 'test_manifest.json')
    selection = read_json(SOURCE / 'selection.json')
    inputs = {f'test_{name}': expected for name, expected in test['files'].items()}
    inputs.update({'selection.json': test['selection_sha256'],
                   'validation.csv': test['validation_sha256'],
                   'inputs.json': selection['inputs_sha256']})
    if (test['scope'] != 'full_validation_frozen_once' or test['split'] != 'test'
            or not test['test_used'] or selection['test_used']
            or test['selected_fixed_lambda'] != selection['selected_fixed_lambda']
            or any(digest(SOURCE / name) != expected for name, expected in inputs.items())):
        raise ValueError('Test metrics do not match the frozen selection')

    original = pd.read_csv(ROOT / 'results/metrics/all_level_metrics.csv',
                           usecols=KEY + METRICS, float_precision='round_trip').set_index(KEY)
    fits = pd.read_csv(SOURCE / 'test_by_seed.csv', float_precision='round_trip')
    hybrid = fits[fits['strategy'].isin(HYBRID)].rename(columns={
        'lead': 'step', 'strategy': 'method', 'wape_pct': 'wape',
        'smase': 'mase', 'coherence_nmae_pct': 'coh_nmae',
    })
    groups = hybrid.groupby(KEY)
    expected = original.index[original.index.get_level_values('method').isin(HYBRID)]
    if (len(original) != 228 or not original.index.is_unique or len(expected) != 36
            or set(groups.groups) != set(expected)
            or not groups['seed'].agg(lambda values: sorted(values) == [42, 43, 44]).all()):
        raise ValueError('Unexpected setting or seed coverage')
    original.loc[expected, METRICS] = groups[METRICS].mean()
    metrics = original.reset_index()

    with (SOURCE / 'test_summary.csv').open(newline='', encoding='utf-8') as stream:
        summary = list(csv.DictReader(stream))
    fixed = coherence.cohort(summary, 'fixed', coherence.LAMBDAS)
    budgets = coherence.cohort(summary, 'budget', coherence.BUDGETS)
    selected = test['selected_fixed_lambda']
    for dataset in coherence.DATASETS:
        if [row['value'] for row in fixed[dataset] if row['selected_fixed_value'] == 'True'] != [selected[dataset]]:
            raise ValueError(f'Unexpected fixed-penalty selection for {dataset}')
        if any(int(row['val_feasible_n']) != selection['budget_feasible'][f"{dataset}/{row['value']}"]
               for row in budgets[dataset]):
            raise ValueError(f'Unexpected validation budget counts for {dataset}')

    output.mkdir(parents=True, exist_ok=False)
    for lang in ('en', 'zh'):
        filename = f'main_accuracy_{lang}.tex'
        rendered = table(metrics, lang, full_validation=True)[0].replace(
            'Generated from locked original-precision metrics; no experiment or test changes.',
            'Generated from archived non-hybrid and full-validation hybrid test metrics.')
        if rendered != (SOURCE / filename).read_text(encoding='utf-8'):
            raise ValueError(f'Rendered table differs from the archived manuscript table: {filename}')
        (output / filename).write_text(rendered, encoding='utf-8', newline='\n')
        copyfile(SOURCE / f'cost_{lang}.tex', output / f'cost_{lang}.tex')
    for suffix in ('csv', 'pdf'):
        filename = f'direct_residual_bu_td.{suffix}'
        copyfile(SOURCE / filename, output / filename)

    with figures.plt.style.context(SOURCE / 'results_publication.mplstyle'):
        figures.plt.rcParams['savefig.bbox'] = None
        figures.mean_ranks(metrics, output)
        figures.anchor_profiles(metrics, output)
    coherence.OUT = output
    limits = ((-2.6, .95), (-2.6, .95), (0, .8))
    unpenalized = {dataset: float(rows[0]['coherence_nmae_pct']) for dataset, rows in fixed.items()}
    with figures.plt.rc_context({'font.family': 'DejaVu Serif', 'font.size': 8.5, 'pdf.fonttype': 42}):
        coherence.draw_penalty(fixed, selected, reduction=True, y_limits=limits)
        coherence.draw_budget(budgets, reduction=True, show_satisfaction=False,
                              unpenalized_coherence=unpenalized, y_limits=limits)
    print(f'Verified 228 setting-method rows and rebuilt manuscript results in {output}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='New output directory')
    rebuild(parser.parse_args().output.resolve())
