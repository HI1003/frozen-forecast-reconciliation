"""Check that verified synthetic metrics render the public tables and figures."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from scripts.analysis import collect_metrics as analysis
from scripts.analysis import render_figures, render_tables
from scripts.reconciliation.hyb_family.support import write_test_metrics
from scripts.reconciliation.storage import test_dir as result_dir, write
from src.reconciliation.settings import strategy_settings


class PaperRendering(TestCase):
    def test_renders_all_result_outputs_and_detects_changed_metrics(self):
        with TemporaryDirectory() as directory:
            run = Path(directory)
            write(run/'validation_frozen.json', {'test_used': False})
            (run/'batch').mkdir()
            (run/'learned_hyb'/'test').mkdir(parents=True)
            write(run/'batch'/'test.started.json', {'selection_sha256': 'synthetic'})
            write(run/'batch'/'run.json', {'schema': 2})
            unit = analysis.P.unit('walmart','chronos2',1,42,'base','fixed')
            write(run/'batch'/'selection.json', {'units': [unit]})
            score = result_dir(run/'batch', unit)
            score.mkdir(parents=True)
            write(score/'complete.json',{})
            write(score/'metrics.json',{'wape_pct': 3})
            _, hashes = write_test_metrics(run/'learned_hyb', [
                {'head': head, 'wape_pct': 2} for head in ('HYB','HYBL','HYBN')
            ], [{'synthetic': True}], [{'synthetic': True}])
            write(run/'learned_hyb'/'test'/'manifest.json', {'test_used': True, 'files': hashes})
            rows, values = [], {}
            controls = ('equal','bottom_mlp_plain','td_features_mlp_plain')
            for d,b,h in analysis.SETTINGS:
                for i,method in enumerate((*analysis.METHODS,*controls)):
                    result = dict(mae=2+i/20, wape_pct=5+i/10,
                                  smase=1+i/40, coherence_nmae_pct=.1)
                    values[d,b,h,method] = result
                    if method in analysis.METHODS:
                        rows.append(dict(dataset=d,base=b,lead=h,method=method,**result))
            contrasts = analysis.comparisons(values)
            hybn = strategy_settings('HYBN')
            tradeoffs = [
                dict(dataset=d,lead='all',mode=mode,value=value,wape_pct_reduction_pct=.2,
                     smase_reduction_pct=-.2,coherence_nmae_pct=.12)
                for d in analysis.P.DATASETS for mode, choices in
                (('fixed',hybn['fixed_penalties']),('budget',hybn['budget_percent'])) for value in choices
            ]
            main = {k:v for k,v in values.items() if k[-1] in analysis.METHODS}
            analysis.write_metrics(run,'accuracy',{
                'accuracy_by_setting.csv':rows,
                'mean_ranks.csv':analysis.mean_ranks(main),
                'mean_reductions.csv':analysis.reduction_summary(contrasts),
                'reductions_by_setting.csv':contrasts,
                'hybn_accuracy_coherence.csv':tradeoffs,
            })
            analysis.write_metrics(run,'costs',{'costs.csv':[
                dict(dataset=d, method=m, hardware='CPU', fit_seconds=None,
                     search_hours=1.2, inference_us_per_origin=4.5)
                for d in analysis.P.DATASETS for m in analysis.METHODS if m != 'base'
            ]})
            accuracy = render_tables.render(run,'accuracy').read_text(encoding='utf-8')
            self.assertIn('Unreconciled',accuracy)
            self.assertIn('MO-L2',accuracy)
            self.assertIn('HYBN',accuracy)
            costs = render_tables.render(run,'costs').read_text(encoding='utf-8')
            self.assertIn('Infer',costs)
            render_figures.render(run)
            figures=list((run/'analysis/figures').glob('*.pdf'))
            self.assertEqual(len(figures),5)
            for path in figures:
                self.assertTrue(path.read_bytes().startswith(b'%PDF-'))
            (run/'analysis/metrics/accuracy_by_setting.csv').write_text('changed',encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'metrics changed'):
                render_tables.render(run,'accuracy')
            (score/'metrics.json').write_text('{}',encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'different frozen scoring run'):
                render_tables.render(run, 'costs')
