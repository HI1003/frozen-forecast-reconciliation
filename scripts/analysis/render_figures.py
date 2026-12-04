"""Render the paper's five result figures from verified metric summaries."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from scripts.analysis.collect_metrics import ACCURACY, P, run_directory, verified_csv
from scripts.analysis.render_tables import BASE_NAMES, DATASET_NAMES, METRIC_NAMES, method_label
from scripts.reconciliation.hyb_family.support import atomic_file
from src.reconciliation.strategies.registry import HEAD_NAMES

COLORS = ('#24618a', '#b34c39')
ANCHORS = dict(BUL='BU', BUN='BU', TDL='TD', TDN='TD', HYBL='HYB', HYBN='HYB')
STYLE = {'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
         'pdf.fonttype': 42, 'figure.dpi': 120}


def rank_figure(rows):
    order = sorted(rows, key=lambda r: float(r['wape_pct']))
    labels = [method_label(r['method']) for r in order]
    positions = np.arange(len(order))
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(8, 5.8), layout='constrained')
    for ax, metric, color in zip(axes, ACCURACY, COLORS, strict=True):
        values = [float(r[metric]) for r in order]
        ax.hlines(positions, 1, values, color=color, alpha=.5)
        ax.scatter(values, positions, color=color, s=17)
        ax.set_title(METRIC_NAMES[metric])
        ax.set_xlabel('Mean rank (lower is better)')
        ax.set_xlim(.8, len(order)+.2)
        ax.set_yticks(positions,labels)
        ax.grid(axis='x',color='.9')
        ax.set_axisbelow(True)
    axes[0].invert_yaxis()
    return fig


def anchor_figure(rows):
    reductions = {(r['dataset'], r['method'], r['reference']): r for r in rows}
    fig, axes = plt.subplots(2, 2, sharey=True, figsize=(9, 6.5), layout='constrained')
    positions = np.arange(len(HEAD_NAMES))
    for i, dataset in enumerate(P.DATASETS):
        for j, ax in enumerate(axes[i]):
            for metric, color, shift, marker in zip(ACCURACY, COLORS, (-.12,.12), ('o','s'), strict=True):
                mask, values = [], []
                for index, method in enumerate(HEAD_NAMES):
                    ref = 'base' if j == 0 else ANCHORS.get(method)
                    if ref is None:
                        continue
                    value = reductions[dataset,method,ref][metric]
                    if value != '':
                        mask.append(index+shift)
                        values.append(float(value))
                ax.scatter(values, mask, s=23, color=color, marker=marker, label=METRIC_NAMES[metric])
            ax.set_yticks(positions,HEAD_NAMES)
            ax.set_title(f'{DATASET_NAMES[dataset]}: '+('vs. base' if j == 0 else 'vs. own anchor'))
            ax.set_xlabel('Mean setting-level error reduction (%)')
            ax.axvline(0,color='.62',lw=.8)
            ax.grid(axis='x',color='.9')
            ax.set_axisbelow(True)
    axes[0,0].invert_yaxis()
    axes[0,0].legend(loc='best',frameon=False,fontsize=8)
    return fig


def direct_figure(rows):
    references = {'BUN':'bottom_mlp_plain','TDN':'td_features_mlp_plain'}
    paired = {(r['dataset'],r['base'],int(r['lead']),r['method']):r for r in rows
              if r['reference'] == references.get(r['method'])}
    fig, axes = plt.subplots(2, 2, figsize=(8.5, 5.6), layout='constrained')
    for i,dataset in enumerate(P.DATASETS):
        leads = P.LEADS[dataset]
        for j,metric in enumerate(ACCURACY):
            ax=axes[i,j]
            for (method,color), (base,line) in (
                ((method,color),(base,line)) for method,color in zip(references,COLORS,strict=True)
                for base,line in zip(P.BASES,('-','--'),strict=True)
            ):
                values = [float(paired[dataset,base,lead,method][metric]) for lead in leads]
                ax.plot(leads, values, linestyle=line, color=color, marker='o', ms=3,
                        label=f'{method}, {BASE_NAMES[base]}')
            ax.set_title(f'{DATASET_NAMES[dataset]}: {METRIC_NAMES[metric]}')
            ax.set_xticks(leads)
            ax.set_xlabel('Forecast lead (days)' if dataset == 'walmart' else 'Forecast lead (hours)')
            ax.set_ylabel('Reduction vs. direct MLP (%)')
            ax.axhline(0,color='.65',lw=.7)
            ax.grid(axis='y',color='.9')
            ax.set_axisbelow(True)
    axes[0,0].legend(loc='best',fontsize=7,frameon=False)
    return fig


def coherence_figure(rows, mode):
    is_budget = mode == 'budget'
    xlabel = 'Validation coherence budget (%)' if is_budget else 'Fixed coherence penalty'
    fig, axes = plt.subplots(2, 2, figsize=(8.5, 5.5), layout='constrained')
    for i,dataset in enumerate(P.DATASETS):
        selected = sorted((r for r in rows if r['dataset']==dataset and r['mode']==mode and r['lead']=='all'),
                          key=lambda r:float(r['value']))
        if not selected:
            raise ValueError(f'No {mode} data for {dataset}')
        x = [float(r['value']) for r in selected]
        left,right = axes[i]
        for metric,color in zip(ACCURACY,COLORS,strict=True):
            left.plot(x,[float(r[f'{metric}_reduction_pct']) for r in selected],
                      color=color,marker='o',ms=3,label=METRIC_NAMES[metric])
        left.axhline(0,color='.65',lw=.7)
        left.set_title(f'{DATASET_NAMES[dataset]}: accuracy')
        left.set_ylabel('Mean paired reduction vs. zero penalty (%)')
        right.plot(x,[float(r['coherence_nmae_pct']) for r in selected],
                   color='#35705c',marker='o',ms=3,label='Test coherence nMAE')
        if is_budget:
            right.plot(x,x,ls=':',color='.55',lw=.9,label='Target budget')
        right.set_title(f'{DATASET_NAMES[dataset]}: coherence')
        right.set_ylabel('Coherence nMAE (%)')
        for ax in (left,right):
            if not is_budget:
                smallest = min(v for v in x if v>0)
                ax.set_xscale('symlog',linthresh=smallest)
            ax.set_xlabel(xlabel)
            ax.grid(axis='y',color='.9')
            ax.set_axisbelow(True)
            if i == 0:
                ax.legend(loc='best',frameon=False,fontsize=7)
    return fig


def render(run):
    names = ('mean_ranks.csv','mean_reductions.csv','reductions_by_setting.csv','hybn_accuracy_coherence.csv')
    data = verified_csv(run,'accuracy',names)
    specifications = (
        ('mean_ranks.pdf',rank_figure,(data[names[0]],)),
        ('strategy_anchor_profiles.pdf',anchor_figure,(data[names[1]],)),
        ('direct_residual_bu_td.pdf',direct_figure,(data[names[2]],)),
        ('hybn_penalty_response.pdf',coherence_figure,(data[names[3]],'fixed')),
        ('hybn_budget_response.pdf',coherence_figure,(data[names[3]],'budget')),
    )
    with plt.rc_context(STYLE):
        for name, plot, args in specifications:
            fig=plot(*args)
            path=run/'analysis'/'figures'/name
            try:
                with atomic_file(path) as file:
                    fig.savefig(file,format='pdf',metadata={'CreationDate':None})
            finally:
                plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=P.ROOT/'runs/paper')
    args=parser.parse_args()
    render(run_directory(parser,args.run))


if __name__ == '__main__':
    main()
