"""Render the paper's accuracy and computational cost tables from checked CSVs."""

import argparse
from pathlib import Path

from scripts.analysis.collect_metrics import ACCURACY, METHODS, P, run_directory, setting, verified_csv
from scripts.reconciliation.hyb_family.support import atomic_file
from src.reconciliation.strategies.registry import HEAD_NAMES

DATASET_NAMES = {'walmart': 'Walmart', 'gefcom2017f': 'GEFCom2017F'}
BASE_NAMES = {'chronos2': 'Chronos-2', 'timesfm25': 'TimesFM 2.5'}
METRIC_NAMES = {'wape_pct': 'WAPE (%)', 'smase': 'sMASE'}
METHOD_NAMES = {'base': 'Unreconciled', 'ols': 'OLS', 'wls_var': 'WLS-var',
                'wls_struct': 'WLS-struct', 'mint_shrink': 'MinT-shrink',
                'Elasso_adapted': 'Elasso (adapted)'}
METHOD_ORDER = ('base', 'ols', 'wls_struct', 'wls_var', 'mint_shrink',
                'MO-L1', 'MO-L2', 'RF', 'LightGBM', 'Elasso_adapted', *HEAD_NAMES)


def latex(value):
    special = {'\\': r'\textbackslash{}', '&': r'\&', '%': r'\%', '$': r'\$',
               '#': r'\#', '_': r'\_', '{': r'\{', '}': r'\}'}
    return ''.join(special.get(ch, ch) for ch in str(value))


def method_label(method):
    return METHOD_NAMES.get(method, method)


def row(cells):
    return ' & '.join(cells) + r' \\'


def grouped_header(label, width):
    return rf'\multicolumn{{{width}}}{{c}}{{{latex(label)}}}'


def checked_index(rows, keys, expected):
    index = {keys(r): r for r in rows}
    if len(index) != len(rows) or set(index) != set(expected):
        raise ValueError('The table input contains missing, duplicate or unexpected settings')
    return index


def accuracy_table(rows):
    if set(METHOD_ORDER) != set(METHODS):
        raise ValueError('Table methods differ from the verified accuracy matrix')
    expected = [(d, b, h, m) for d in P.DATASETS for b in P.BASES
                for h in P.LEADS[d] for m in METHOD_ORDER]
    index = checked_index(rows, lambda r: (*setting(r), r['method']), expected)
    lines = [r'\begin{table}[htbp]', r'\centering', r'\begingroup', r'\small',
             r'\caption{All-level WAPE and sMASE across the forecasting settings.}',
             r'\label{tab:main_wape}', r'\setlength{\tabcolsep}{3pt}',
             r'\begin{tabular}{l*{12}{r}}', r'\toprule']
    for dataset in P.DATASETS:
        leads = P.LEADS[dataset]
        columns = [(base, metric, lead) for base in P.BASES for metric in ACCURACY for lead in leads]
        minima = {
            (base, metric, lead): min(float(index[dataset,base,lead,method][metric]) for method in METHOD_ORDER)
            for base,metric,lead in columns
        }
        lines.append(row([rf'\multicolumn{{13}}{{l}}{{\textit{{{DATASET_NAMES[dataset]}}}}}']))
        lines.append(row(['Method', *(grouped_header(BASE_NAMES[b], 6) for b in P.BASES)]))
        lines.append(row(['', *(grouped_header(METRIC_NAMES[m], 3) for _ in P.BASES for m in ACCURACY)]))
        lines.append(row(['', *(f'$h={h}$' for _,_,h in columns)]))
        lines.append(r'\midrule')
        for method in METHOD_ORDER:
            if method in ('ols', 'BU'):
                lines.append(r'\midrule')
            values = [latex(method_label(method))]
            for base, metric, lead in columns:
                value = float(index[dataset,base,lead,method][metric])
                formatted = f'{value:.3f}'
                values.append(r'\textbf{' + formatted + '}' if value == minima[base,metric,lead] else formatted)
            lines.append(row(values))
        lines.append(r'\bottomrule' if dataset == P.DATASETS[-1] else r'\midrule')
    lines.extend([r'\end{tabular}', r'\endgroup', r'\end{table}'])
    return '\n'.join(lines)+'\n'


def cost_table(rows):
    methods = METHOD_ORDER[1:]
    expected = [(d,m) for d in P.DATASETS for m in methods]
    index = checked_index(rows, lambda r: (r['dataset'],r['method']), expected)
    lines = [r'\begin{table}[htbp]', r'\centering', r'\small',
             r'\caption{Reconciliation fitting, search and inference costs.}',
             r'\label{tab:cost}', r'\begin{tabular}{llrrrrrr}', r'\toprule',
             row(['', '', *(grouped_header(DATASET_NAMES[d], 3) for d in P.DATASETS)]),
             row(['Method', 'Inference device', *(['Fit (s)', 'Search (h)', r'Infer ($\mu$s)']*len(P.DATASETS))]),
             r'\midrule']
    fields = ('fit_seconds','search_hours','inference_us_per_origin')
    for method in methods:
        values = [index[d,method] for d in P.DATASETS]
        device = ' / '.join(dict.fromkeys(v['hardware'] for v in values))
        cells = [f'{float(v[k]):.3f}' if v[k] else '--' for v in values for k in fields]
        if method == 'BU':
            lines.append(r'\midrule')
        lines.append(row([latex(method_label(method)), latex(device), *cells]))
    lines.extend([r'\bottomrule', r'\end{tabular}', r'\end{table}'])
    return '\n'.join(lines)+'\n'


def render(run, group):
    if group == 'accuracy':
        filename = 'accuracy_by_setting.csv'
        content = accuracy_table(verified_csv(run, group, [filename])[filename])
        output = 'main_accuracy_en.tex'
    else:
        filename = 'costs.csv'
        content = cost_table(verified_csv(run, group, [filename])[filename])
        output = 'cost_en.tex'
    path = run/'analysis'/'tables'/output
    with atomic_file(path) as stream:
        stream.write(content.encode('utf-8'))
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('group', choices=('accuracy','costs'))
    parser.add_argument('--run', type=Path, default=P.ROOT/'runs/paper')
    args = parser.parse_args()
    print(render(run_directory(parser,args.run), args.group))


if __name__ == '__main__':
    main()
