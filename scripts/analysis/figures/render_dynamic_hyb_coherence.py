"""Render the dynamic-anchor HYBN trade-offs from sealed summary files."""

import argparse
import csv
from hashlib import sha256
import json
from math import log10
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, MaxNLocator, MultipleLocator

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'results/revisions/dynamic_hyb_coherence'
DATASETS = ('walmart', 'gefcom2017f')
TITLES = ('Walmart', 'GEFCom2017F')
COLORS = ('#2868A2', '#A85119')
LAMBDAS = ('0', '0.001', '0.003', '0.01', '0.03', '0.1', '0.3', '1', '3', '10')
BUDGETS = ('0.05', '0.10', '0.20', '0.30', '0.50', '0.75')
METRICS = (
    ('wape_pct_change_pct', 'WAPE change (%)'),
    ('smase_change_pct', 'sMASE change (%)'),
    ('coherence_nmae_pct', 'Coherence nMAE (%)'),
)
SOURCES = {
    'early': '2497779ce805a5cb4289674e889c19bae5690a6c03fcaf43a4537ca42685b79f',
    'test': '62a7b72c42a01bcbdd1ee977a2cfacc03f43e787bbe88003ac04dcb27a162d68',
}
CHOICES_SHA = '0a6c782959d9e56a1c7f4f63bffbdd195da1f79040d990557c8dee596526ced0'
SELECTION_SHA = '74dd61fa5c0a18a933d12999563cc29e247fd6746cbaf02ee796fcf089ff207f'


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def read_source(split, run):
    source = run / split if run else OUT
    manifest_path = source / ('manifest.json' if run else f'{split}_manifest.json')
    summary_path = source / ('summary.csv' if run else f'{split}_summary.csv')
    manifest = json.loads(manifest_path.read_text())
    if (manifest['split'] != split or manifest['test_used'] != (split == 'test')
            or manifest['selection_sha256'] != SELECTION_SHA
            or manifest['files']['summary.csv'] != SOURCES[split]
            or sha(summary_path) != SOURCES[split]):
        raise ValueError(f'Unexpected sealed {split} summary or manifest')
    if run:
        (OUT / f'{split}_manifest.json').write_bytes(manifest_path.read_bytes())
        (OUT / f'{split}_summary.csv').write_bytes(summary_path.read_bytes())
    with summary_path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def cohort(rows, mode, values):
    rows = [r for r in rows if r['lead'] == 'all' and r['mode'] == mode]
    keyed = {(r['dataset'], r['value']): r for r in rows}
    expected = {(dataset, value) for dataset in DATASETS for value in values}
    if len(rows) != len(expected) or set(keyed) != expected or any(r['n'] != '18' for r in rows):
        raise ValueError(f'Unexpected {mode} cohort')
    return {dataset: [keyed[dataset, value] for value in values] for dataset in DATASETS}


def values_for(rows, metric):
    return [float(r[metric]) for r in rows]


def style(ax, ylabel=None):
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color('#BEC8D1')
    ax.tick_params(length=0, pad=4)
    ax.grid(axis='y', color='#E4EAF0', lw=.6)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=7.4)
    else:
        ax.tick_params(labelleft=False)


def draw_line(ax, x, ys, color):
    ax.plot(x, ys, color=color, lw=1.3, marker='o', ms=3.5)


def save(fig, stem):
    fig.savefig(OUT / f'{stem}.pdf', metadata={'CreationDate': None, 'ModDate': None})
    plt.close(fig)


def draw_penalty(fixed, selected, *, reduction=False, y_limits=None):
    fig, axes = plt.subplots(3, 2, sharex=True, sharey='row', figsize=(7.45, 4.35),
                             layout='constrained')
    x = [-3.6] + [log10(float(value)) for value in LAMBDAS[1:]]
    for col, (dataset, title, color) in enumerate(zip(DATASETS, TITLES, COLORS, strict=True)):
        selected_index = LAMBDAS.index(selected[dataset])
        axes[0, col].set_title(title, fontweight='bold')
        for row, (metric, label) in enumerate(METRICS):
            if reduction and row < 2:
                label = label.replace('change', 'reduction')
            ax = axes[row, col]
            style(ax, label if col == 0 else None)
            direction = -1 if reduction and row < 2 else 1
            ys = [direction * value for value in values_for(fixed[dataset], metric)]
            ax.axhline(ys[0], color='#6E7881', linestyle='--', lw=.85)
            if reduction:
                ax.plot(x[0], ys[0], color=color, marker='o', ms=3.5)
                draw_line(ax, x[1:], ys[1:], color)
            else:
                draw_line(ax, x, ys, color)
            ax.scatter(x[selected_index], ys[selected_index], marker='D', s=30,
                       facecolors='white', edgecolors='#263645', linewidths=1.05, zorder=5)
            if row == 2:
                ax.set_ylim(bottom=0)
                ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
            elif reduction:
                ax.yaxis.set_major_locator(MultipleLocator(1))
            if y_limits is not None:
                ax.set_ylim(y_limits[row])
        bottom = axes[-1, col]
        bottom.set_xticks(x, LAMBDAS, rotation=35, ha='right', rotation_mode='anchor')
        bottom.set_xlabel(r'Fixed penalty $\lambda$')
        if reduction:
            midpoint = (x[0] + x[1]) / 2
            for center in (midpoint - .055, midpoint + .055):
                bottom.plot([center - .035, center + .035], [-.023, .023],
                            transform=bottom.get_xaxis_transform(), color='#6E7881',
                            lw=.8, clip_on=False)
    save(fig, 'hybn_penalty_response')


def draw_budget(budgets, *, show_validation=False, reduction=False, show_satisfaction=True,
                unpenalized_coherence=None, y_limits=None):
    height = 4.35
    row_heights = [1, 1, 1]
    if show_satisfaction:
        height = 5.40 if reduction else 5.05
        row_heights.append(.86)
    fig, axes = plt.subplots(len(row_heights), 2, sharex=True, sharey='row',
                             figsize=(7.45, height), layout='constrained', height_ratios=row_heights)
    fig.get_layout_engine().set(hspace=.06)
    x = [float(value) for value in BUDGETS]
    for col, (dataset, title, color) in enumerate(zip(DATASETS, TITLES, COLORS, strict=True)):
        axes[0, col].set_title(title, fontweight='bold')
        for row, (metric, label) in enumerate(METRICS):
            direction = -1 if reduction and row < 2 else 1
            if direction < 0:
                label = label.replace('change', 'reduction')
            ax = axes[row, col]
            style(ax, label if col == 0 else None)
            if metric == 'coherence_nmae_pct':
                ax.plot(x, x, linestyle=':', color='#6E7881', lw=1.1)
                if unpenalized_coherence is not None:
                    ax.axhline(unpenalized_coherence[dataset], color='#6E7881', linestyle='--', lw=.85)
                ax.set_ylim(bottom=0)
            else:
                ax.axhline(0, color='#6E7881', linestyle='--', lw=.85)
                if reduction and y_limits is not None:
                    ax.yaxis.set_major_locator(MultipleLocator(1))
            draw_line(ax, x, [direction * value for value in values_for(budgets[dataset], metric)], color)
            if y_limits is not None:
                ax.set_ylim(y_limits[row])

        ax = axes[-1, col]
        ax.set_xlim(.005, .79)
        rotation = 55 if reduction and show_satisfaction else 35
        ax.set_xticks(x, BUDGETS, rotation=rotation, ha='right', rotation_mode='anchor')
        ax.set_xlabel(r'Coherence budget $100\epsilon$ (%)')
        if not show_satisfaction:
            continue
        counts = [int(r['feasible_n']) for r in budgets[dataset]]
        style(ax, 'Feasible fits' if col == 0 else None)
        ax.set_ylim(12.1, 20.1)
        ax.set_yticks([14, 18] if show_validation else [13, 18])
        if show_validation:
            validation = [int(r['val_feasible_n']) for r in budgets[dataset]]
            ax.plot(x, validation, ls='--', color='#6E7881', lw=1.3, label='Validation', zorder=1.5)
            ax.plot(x, counts, color=color, lw=1.3, marker='o', ms=3.5, label='Test')
            if col == 0:
                ax.legend(loc='lower right', frameon=False, fontsize=7, ncol=2)
        else:
            draw_line(ax, x, counts, color)
        for index, (budget, count) in enumerate(zip(x, counts, strict=True)):
            offset = (-6, 6, 0, 0, 0, 0)[index]
            vertical_offset = 3
            if show_validation:
                offset = 0
                if index == 0 and count < validation[index]:
                    vertical_offset = -4
                elif count == validation[index] - 1:
                    offset, vertical_offset = 7, -4
            ax.annotate(f'{count}/18', (budget, count), xytext=(offset, vertical_offset),
                        textcoords='offset points', ha='center',
                        va='bottom' if vertical_offset > 0 else 'top', fontsize=6.8)
    save(fig, 'hybn_budget_response')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sealed-run', type=Path, help='Import the original sealed summaries')
    run = parser.parse_args().sealed_run
    OUT.mkdir(parents=True, exist_ok=True)
    early, test = (read_source(split, run) for split in SOURCES)
    choices_path = run / 'early/choices.json' if run else OUT / 'early_choices.json'
    if sha(choices_path) != CHOICES_SHA:
        raise ValueError('Unexpected early-validation choices')
    choices = json.loads(choices_path.read_text())
    if choices['test_used'] is not False:
        raise ValueError('Early-validation choices must precede test')
    if run:
        (OUT / 'early_choices.json').write_bytes(choices_path.read_bytes())
    selected = choices['selected_lambda']
    fixed = cohort(test, 'fixed', LAMBDAS)
    budgets = cohort(test, 'budget', BUDGETS)
    early_budgets = cohort(early, 'budget', BUDGETS)
    for dataset in DATASETS:
        if [r['value'] for r in fixed[dataset] if r['selected_fixed_value'] == 'True'] != [selected[dataset]]:
            raise ValueError(f'Inconsistent validation choice for {dataset}')
        if any(r['feasible_n'] != r['n'] for r in early_budgets[dataset]):
            raise ValueError(f'Unexpected early budget feasibility for {dataset}')

    plt.rcParams.update({'font.family': 'DejaVu Serif', 'font.size': 8.5, 'pdf.fonttype': 42})
    draw_penalty(fixed, selected)
    draw_budget(budgets)
    source_files = ('early_manifest.json', 'early_summary.csv', 'early_choices.json',
                    'test_manifest.json', 'test_summary.csv')
    output_files = ('hybn_penalty_response.pdf', 'hybn_budget_response.pdf')
    manifest = {
        'source_run': 'hybn-local-mlp-coherence-20261129-scott',
        'interpretation': 'Exploratory after prior inspection of HYB anchor results.',
        'selection_sha256': SELECTION_SHA,
        'selected_fixed_lambda': selected,
        'inputs': {name: sha(OUT / name) for name in source_files},
        'outputs': {name: sha(OUT / name) for name in output_files},
    }
    (OUT / 'source_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
    main()
