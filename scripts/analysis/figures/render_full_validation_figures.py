"""Results figures for the full-validation manuscript."""

from math import isfinite
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from scripts.analysis.figures import render_dynamic_hyb_coherence as coherence
from scripts.analysis.figures import render_paper_figures as profiles

INK = '#263645'
GRAY = '#788793'
BLUE = '#2868A2'
TEAL = '#268276'
ORANGE = '#AD5B24'
GRID = '#E5EAF0'


def save(fig, output: Path, name):
    fig.savefig(output / name, bbox_inches=None, metadata={'CreationDate': None, 'ModDate': None})
    plt.close(fig)


def mean_ranks(metrics, output):
    matrix = metrics.pivot(index=profiles.KEY, columns='method', values=['wape', 'mase'])
    ranks = {metric: matrix[metric].rank(axis=1).mean() for metric, _ in profiles.METRICS}
    methods = ranks['wape'].sort_values(kind='stable').index
    labels = {'base': 'Unreconciled', 'Elasso_adapted': 'Elasso (adapted)', 'HYBN': 'HYBN†'}
    rows = range(len(methods))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.52), sharex=True, sharey=True)
    fig.subplots_adjust(left=.185, right=.98, bottom=.11, top=.93, wspace=.12)
    for panel, (ax, (metric, title)) in enumerate(zip(axes, profiles.METRICS, strict=True)):
        positions = ranks[metric].loc[methods]
        for row, rank in enumerate(positions):
            ax.scatter(rank, row, s=22, color=GRAY, marker='o', zorder=3)
            ax.annotate(f'{rank:.2f}', (rank, row), xytext=(5, 0), textcoords='offset points',
                        va='center', color=INK, fontsize=7.5)
        ax.set_title(f'({chr(97 + panel)}) {title}', loc='left', fontweight='bold', color=INK, pad=7)
        ax.set(xlim=(.7, 21.4), ylim=(len(methods)-.48, -.52), xticks=[1, 4, 7, 10, 13, 16, 19])
        ax.set_yticks(rows, [labels.get(method, method) for method in methods])
        ax.tick_params(axis='y', length=0, labelleft=panel == 0, labelsize=8.3)
        ax.spines['left'].set_visible(False)
        ax.grid(axis='x', color=GRID, linewidth=.7)
        ax.grid(axis='y', color=GRID, linewidth=.45)
    fig.supxlabel('Mean rank (lower is better)', color=INK, fontsize=8.8, y=.019)
    save(fig, output, 'mean_ranks.pdf')


def anchor_profiles(metrics, output):
    references = {'BUL': 'BU', 'BUN': 'BU', 'TDL': 'TD', 'TDN': 'TD', 'HYBL': 'HYB', 'HYBN': 'HYB'}
    base_effects = profiles.strategy_setting_reductions(metrics)
    anchor_effects = profiles.strategy_setting_reductions(metrics, references=references)
    keys = ['dataset', 'metric', 'method']
    base_groups = base_effects.groupby(keys).reduction
    anchor_groups = anchor_effects.groupby(keys).reduction
    assert len(base_effects) == 216 and base_groups.count().eq(6).all()
    assert len(anchor_effects) == 144 and anchor_groups.count().eq(6).all()
    base_means, anchor_means = base_groups.mean(), anchor_groups.mean()
    assert anchor_means.map(isfinite).all()
    positions = [0, 1, 2, 3.45, 4.45, 5.45, 6.90, 7.90, 8.90]
    colors = [TEAL] * 3 + [ORANGE] * 3 + [BLUE] * 3
    markers = ['o', 's', 'D'] * 3
    fig = plt.figure(figsize=(7.2, 4.90))
    panels = fig.add_gridspec(2, 2, left=.105, right=.985, bottom=.11, top=.896,
                             wspace=.17, hspace=.36)
    signed = lambda value: f'{value:+.2f}'.replace('-', '−')
    for row, (dataset, name, _) in enumerate(profiles.DATASETS):
        for col, (metric, title) in enumerate(profiles.METRICS):
            cells = panels[row, col].subgridspec(1, 2, width_ratios=(3.7, 1), wspace=.07)
            ax = fig.add_subplot(cells[0, 0])
            strip = fig.add_subplot(cells[0, 1], sharey=ax)
            values = base_means.loc[dataset, metric].loc[profiles.METHODS]
            corrections = anchor_means.loc[dataset, metric]
            for y, (method, value), color, marker in zip(positions, values.items(), colors, markers, strict=True):
                ax.scatter(value, y, s=22, color=color, marker=marker, zorder=3)
                label_on_left = -12 < value < 0
                ax.annotate(signed(value), (value, y), xytext=(-5 if label_on_left else 5, 0),
                            textcoords='offset points', ha='right' if label_on_left else 'left',
                            va='center', color=INK, fontsize=8)
                correction = signed(corrections[method]) if method in references else '—'
                strip.text(.5, y, correction, ha='center', va='center', fontsize=8.4,
                           color=INK if method in references else GRAY)
            ax.set_title(f'({chr(97 + 2*row + col)}) {name} · {title}', loc='left',
                         fontweight='bold', color=INK, pad=21)
            ax.text(0, 1.015, 'vs unreconciled', transform=ax.transAxes,
                    va='bottom', color=INK, fontsize=8.3)
            strip.text(.5, 1.015, 'vs anchor', transform=strip.transAxes,
                       ha='center', va='bottom', color=INK, fontsize=8.3)
            ax.set(xlim=(-21, 12), ylim=(9.5, -.6), xticks=[-20, -15, -10, -5, 0, 5, 10])
            strip.set(xlim=(0, 1))
            strip.set_axis_off()
            strip.axvspan(0, 1, color='#F2F6F9', zorder=0)
            ax.set_yticks(positions, ['HYBN†' if m == 'HYBN' else m for m in profiles.METHODS])
            ax.tick_params(axis='y', length=0, labelsize=8.2)
            ax.tick_params(axis='x', labelbottom=row == 1)
            ax.spines['left'].set_visible(False)
            ax.grid(axis='x', color=GRID, linewidth=.65)
            ax.axvline(0, color=GRAY, lw=.9, zorder=2)
            for gap in (2.725, 6.175):
                ax.axhline(gap, color=GRID, lw=.85)
                strip.axhline(gap, color=GRID, lw=.75)
    assert base_means.between(-21, 12).all()
    fig.supxlabel('Mean error reduction (%)', color=INK, fontsize=8.8, y=.022)
    save(fig, output, 'strategy_anchor_profiles.pdf')


def budget_strip(fig, budgets):
    ax = fig.add_axes((.125, .027, .855, .145))
    ax.set(xlim=(0, 7.7), ylim=(0, 3.15))
    ax.set_axis_off()
    ax.text(0, 3.06, 'Test budget satisfaction', color=INK, fontsize=8.4, weight='bold', va='top')
    ax.text(7.7, 3.06, 'Validation: 18/18 at every budget in both datasets',
            ha='right', va='top', color=INK, fontsize=7.6)
    ax.axhspan(1.29, 2.25, color='#F2F6F9')
    ax.text(.10, 1.76, 'Budget (%)', va='center', fontsize=8.2, color=INK)
    for col, value in enumerate(coherence.BUDGETS):
        ax.text(2.17 + col, 1.76, value, va='center', ha='center', fontsize=8.2, color=INK)
    for row, (dataset, title) in enumerate(zip(coherence.DATASETS, coherence.TITLES, strict=True)):
        y = .94 - .63 * row
        ax.text(.10, y, title, va='center', fontsize=8.2, color=INK)
        for col, point in enumerate(budgets[dataset]):
            ax.text(2.17 + col, y, f"{point['feasible_n']}/{point['n']}", va='center',
                    ha='center', fontsize=8.2, color=INK)
    ax.axhline(.02, color=GRID, lw=.8)


def hybn_tradeoff(fixed, budgets, selected, output):
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.02), sharex=True, sharey='row')
    fig.subplots_adjust(left=.125, right=.98, bottom=.27, top=.855, wspace=.16, hspace=.28)
    handles = [
        Line2D([], [], marker='o', ls='', color=BLUE, label='Fixed penalty'),
        Line2D([], [], marker='s', ls='', color=ORANGE, mfc='none', label='Adaptive budget'),
        Line2D([], [], marker='o', ls='', color=BLUE, mfc='none', label=r'$\lambda=0$ reference'),
        Line2D([], [], marker='D', ls='', color=INK, mfc='none', ms=7, label='Validation choice'),
    ]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.54, .985),
               ncol=4, frameon=False, fontsize=8.2, columnspacing=1.25, handletextpad=.35)
    offsets = {
        'walmart': [(-12, 19), (18, 11), (33, -15)],
        'gefcom2017f': [(12, 12), (12, 9)],
    }
    for col, (dataset, title) in enumerate(zip(coherence.DATASETS, coherence.TITLES, strict=True)):
        fixed_rows, budget_rows = fixed[dataset], budgets[dataset]
        fixed_x = coherence.values_for(fixed_rows, 'coherence_nmae_pct')
        budget_x = coherence.values_for(budget_rows, 'coherence_nmae_pct')
        selection = coherence.LAMBDAS.index(selected[dataset])
        for row, (metric, label) in enumerate(coherence.METRICS[:2]):
            ax = axes[row, col]
            fixed_y = [-v for v in coherence.values_for(fixed_rows, metric)]
            budget_y = [-v for v in coherence.values_for(budget_rows, metric)]
            ax.axhline(0, color=GRAY, lw=.85, linestyle=(0, (4, 2)), zorder=1)
            ax.scatter(fixed_x[1:], fixed_y[1:], s=24, color=BLUE, linewidths=.5, zorder=3)
            ax.scatter(budget_x, budget_y, s=38, marker='s', facecolors='none',
                       edgecolors=ORANGE, linewidths=1.0, zorder=4)
            ax.scatter(fixed_x[0], fixed_y[0], s=29, facecolors='white',
                       edgecolors=BLUE, linewidths=1.0, zorder=5)
            ax.scatter(fixed_x[selection], fixed_y[selection], s=83, marker='D', facecolors='none',
                       edgecolors=INK, linewidths=1.0, zorder=6)
            ax.set(xlim=(-.012, .50), xticks=[0, .10, .20, .30, .40, .50])
            ax.margins(y=.23)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.grid(color=GRID, lw=.6)
            if col == 0:
                ax.set_ylabel(f"Mean paired\n{label.replace('change', 'reduction')}", fontsize=8.6)
            if row == 0:
                ax.set_title(title, loc='left', fontweight='bold', color=INK, pad=7)
                labels = [
                    (r'$\lambda=0$ / 0.75% budget', (fixed_x[0], fixed_y[0])),
                    ('0.05% budget', (budget_x[0], budget_y[0])),
                ]
                if selection:
                    labels.insert(1, (rf'$\lambda={selected[dataset]}$', (fixed_x[selection], fixed_y[selection])))
                for (message, point), (dx, dy) in zip(labels, offsets[dataset], strict=True):
                    ax.annotate(message, point, xytext=(dx, dy), textcoords='offset points',
                                ha='left' if dx > 0 else 'right', va='bottom' if dy > 0 else 'top',
                                color=INK, fontsize=7.5, zorder=7,
                                arrowprops=dict(arrowstyle='-', lw=.6, color=GRAY, shrinkB=5))
    fig.supxlabel('Mean coherence nMAE (%)', color=INK, fontsize=8.8, y=.201)
    budget_strip(fig, budgets)
    save(fig, output, 'hybn_tradeoff.pdf')
