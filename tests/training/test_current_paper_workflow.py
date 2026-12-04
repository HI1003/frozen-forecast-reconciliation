"""Exercise joint freezing, summary arithmetic and deployment timing synthetically."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import numpy as np

from scripts.analysis import collect_metrics as report
from scripts.reconciliation import freeze_selections, storage
from scripts.reconciliation.freeze_selections import freeze, require_joint
from src.reconciliation.evaluation.timing import time_passes, verify_timing


class CurrentPaperWorkflow(TestCase):
    def test_joint_freeze_binds_identical_archives_and_both_selections(self):
        with TemporaryDirectory() as folder:
            repo = Path(folder).resolve()
            root = repo/'runs'/'paper'
            batch, hybrid = root/'batch', root/'learned_hyb'
            batch.mkdir(parents=True)
            hybrid.mkdir()
            forecast = root/'forecasts.npz'
            sidecar = forecast.with_suffix('.meta.json')
            forecast.write_bytes(b'synthetic forecasts')
            sidecar.write_bytes(b'{}')
            archives = {'toy/base': dict(path=str(forecast), sha256=storage.sha(forecast),
                                         metadata_sha256=storage.sha(sidecar))}
            storage.write(batch/'run.json', dict(schema=2, inputs={'toy/base': str(forecast)},
                          input_hashes={str(p): storage.sha(p) for p in (forecast, sidecar)},
                          source_hashes={}))
            storage.write(batch/'selection.json', dict(test_used=False, files={}))
            storage.write(hybrid/'inputs.json', dict(archives=archives))
            storage.write(hybrid/'selection.json', dict(test_used=False))
            storage.write(hybrid/'anchors.json', dict())
            (hybrid/'validation.csv').write_text('validation only', encoding='utf-8')
            seal = {p.name: storage.sha(p) for p in hybrid.iterdir()}
            with self.assertRaises(FileNotFoundError):
                require_joint(root)
            storage.write(hybrid/'test.preflight.json', dict(test_used=False, seal=seal, archives={}))
            with self.assertRaisesRegex(ValueError, 'same frozen forecasts'):
                freeze(root)
            (hybrid/'test.preflight.json').write_text(
                json.dumps(dict(test_used=False, seal=seal, archives=archives)), encoding='utf-8')
            with mock.patch.object(freeze_selections, 'ROOT', repo), mock.patch(
                'sys.argv', ['freeze_selections', '--run', str(root)]
            ):
                freeze_selections.main()
            self.assertFalse(require_joint(root)['test_used'])
            (hybrid/'selection.json').write_text('{}', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'freeze changed'):
                require_joint(root)

    def test_seed_averaging_and_setting_ranks(self):
        rows = []
        seed_counts = {m: (42,43,44) for m in report.METHODS}
        for d, b, h in report.SETTINGS:
            for method in report.METHODS:
                for seed in seed_counts[method]:
                    value = 1 + (seed-42) if method in ('BU', 'BUN') else 4.
                    rows.append(dict(dataset=d, base=b, lead=h, method=method, seed=seed,
                                     **{m: value for m in report.METRICS}))
        mean = report.average_settings(rows, report.METHODS, seed_counts)
        self.assertEqual(len(mean), 19*12)
        self.assertEqual({r['wape_pct'] for r in report.mean_ranks(mean) if r['method'] in ('BU','BUN')}, {1.5})
        with self.assertRaisesRegex(ValueError, 'seed coverage'):
            report.average_settings(rows[:-1], report.METHODS, seed_counts)


    def test_combined_report_uses_learned_hyb_and_writes_all_setting_rows(self):
        from scripts.reconciliation.hyb_family.support import write_csv, write_test_metrics

        with TemporaryDirectory() as folder:
            root = Path(folder)
            hybrid = root/'learned_hyb'
            test = hybrid/'test'
            test.mkdir(parents=True)
            input_artifacts = ('selection.json', 'test.started.json', 'test.preflight.json')
            for name in input_artifacts:
                storage.write(hybrid/name, {})
            metrics = dict(mae=1., wape_pct=2., smase=.9, coherence_nmae_pct=.1)
            points, references, batch_units = [], [], []
            for dataset, base, lead in report.SETTINGS:
                cell = dict(dataset=dataset, base=base, lead=lead)
                for head in ('HYB', 'HYBL', 'HYBN', 'HYBN-lam0.01'):
                    for seed in (42, 43, 44):
                        points.append(dict(cell, head=head.split('-')[0], strategy=head, seed=seed, origins=7, **metrics))
                references.append(dict(cell, reference='equal', **metrics))
                for method in (*report.P.METHODS, 'bottom_mlp_plain', 'td_features_mlp_plain'):
                    seeds = (42,) if method in (*report.P.FIXED, 'Elasso_adapted') else (42, 43, 44)
                    batch_units.extend(dict(cell, method=method, seed=seed) for seed in seeds)
            rows, files = write_test_metrics(hybrid, points, [dict(head='HYBN', mae_change_pct=-3,
                            wape_pct_change_pct=-4, smase_change_pct=-5)], references)
            self.assertEqual(rows['methods/HYBN/test/metrics_by_seed.csv'], 72)
            storage.write(test/'manifest.json', dict(test_used=True,
                selection_sha256=storage.sha(hybrid/'selection.json'),
                test_started_sha256=storage.sha(hybrid/'test.started.json'),
                preflight_sha256=storage.sha(hybrid/'test.preflight.json'),
                files=files,
                windows={d: dict(origins=7, origin_indices_sha256='synthetic')
                         for d in report.P.DATASETS}))
            batch_score = dict(mae=2., level_metrics={'all': dict(wape=4., mase=1.8)},
                               coherence_nmae_pct=.2, n_origins=7, origins_sha256='synthetic')
            with mock.patch.object(report, 'require_joint'), mock.patch.object(storage, 'frozen_units',
                    return_value=batch_units), mock.patch.object(storage, 'scored_unit', return_value=batch_score):
                outputs = report.scored_rows(root)
            main = outputs['accuracy_by_setting.csv']
            self.assertEqual(len(main), 12*19)
            self.assertEqual({row['wape_pct'] for row in main if row['method']=='HYB'}, {2.})
            self.assertFalse(any(row['method']=='HYBN-lam0.01' for row in main))
            self.assertEqual(outputs['hybn_accuracy_coherence.csv'][0]['wape_pct_reduction_pct'], 4.)
            for name, rows in outputs.items():
                write_csv(root/'analysis'/'metrics'/name, rows)
                self.assertGreater((root/'analysis'/'metrics'/name).stat().st_size, 0)


    def test_batch_and_learned_metrics_share_scale_and_denominators(self):
        from scripts.reconciliation.hyb_family.evaluate import point_metrics
        from src.data.hierarchy import Hierarchy
        from src.analysis.metrics import coherence_nmae, level_metrics

        summing = np.array([[1.,1.],[1.,1.],[1.,1.],[1.,0.],[0.,1.]])
        hierarchy = Hierarchy(['T','M1','M2','a','b'], summing,
                              dict(top=np.array([0]), middle1=np.array([1]), middle2=np.array([2]),
                                   bottom=np.array([3,4])))
        truth = np.array([[2.,3.],[1.,5.]]) @ summing.T
        pred = truth + np.array([[.6,-.2,.5,-.5,.2],[-.2,.3,.6,-.2,.8]])
        seasonal = np.array([1.2,1.3,.9,.2,1.5])
        batch = level_metrics(pred, truth, hierarchy, seasonal)['all']
        hybrid = point_metrics(pred, truth, hierarchy, seasonal, 10., 1.)
        self.assertEqual(batch['wape'], hybrid['wape_pct'])
        self.assertEqual(batch['mase'], hybrid['smase'])
        self.assertEqual(coherence_nmae(pred, hierarchy, 10.), hybrid['coherence_nmae_pct'])

    def test_prepared_layer_allocation_preserves_mix_and_uniform_fallback(self):
        from types import SimpleNamespace

        from scripts.reconciliation.run_bu_td_and_baselines import fixed_prediction
        from src.reconciliation.baseline.middle_out import prepare_middle_out
        from src.reconciliation.strategies.hybrid_allocation import LayerAllocation

        summing = np.array([[1.,1.],[1.,1.],[1.,1.],[1.,0.],[0.,1.]])
        indices = dict(top=[0], middle1=[1], middle2=[2], bottom=[3,4])
        hierarchy = SimpleNamespace(S=summing, level_index=indices)
        layer = LayerAllocation(summing, indices)
        raw = np.array([[12.,8.,4.,1.,3.], [9.,6.,2.,0.,-1.]])
        expected = np.array([[[3.,2.,1.,1.],[9.,6.,3.,3.]],
                             [[4.5,3.,1.,0.],[4.5,3.,1.,0.]]])
        np.testing.assert_array_equal(layer.components(raw), expected)
        for method, level in (('MO-L1', 1), ('MO-L2', 2)):
            pred = expected[:,:,level] @ summing.T
            np.testing.assert_array_equal(prepare_middle_out(method, hierarchy)(raw), pred)
            data = SimpleNamespace(hierarchy=hierarchy)
            np.testing.assert_array_equal(fixed_prediction(method, data, raw, raw), pred)


    def test_learned_preflight_checks_hybrid_shapes_and_coherence_on_validation(self):
        import torch

        from scripts.reconciliation.hyb_family import evaluate
        from src.reconciliation.training.hyb_family import hierarchy, residual_model
        from src.reconciliation.strategies.hyb.model import build_hyb
        from src.reconciliation.strategies.hybrid_allocation import LayerAllocation

        summing = np.array([[1.,1.],[1.,1.],[1.,1.],[1.,0.],[0.,1.]])
        raw = np.array([[12.,8.,4.,1.,3.], [9.,6.,2.,0.,-1.]])
        arrays = dict(S=summing, bottom_idx=np.array([3,4]), level_codes=np.array([0,1,2,3,3]),
                      node_names=np.array(['T','M1','M2','a','b']),
                      raw_train=raw, raw_val=raw, x_train=np.zeros((2,8)), x_val=np.zeros((2,8)),
                      y_val=np.zeros_like(raw))
        tree = hierarchy(arrays)
        arrays['p_val'] = LayerAllocation(tree.S, tree.level_index).components(raw)
        cell = dict(dataset='walmart', base='chronos2', lead=1)
        key = evaluate.cell_id(cell)
        weights = evaluate.WEIGHTING | {'datasets': {'walmart': {}}}
        expected = float((arrays['p_val'].mean(axis=-1) @ summing.T).mean())
        selected, states = [], {'HYB': build_hyb(arrays).state_dict()}
        for head, mode, value in (evaluate.ANCHOR, evaluate.VARIANTS[0],
                                  evaluate.VARIANTS[1], evaluate.VARIANTS[-1]):
            unit = dict(cell, seed=evaluate.PLAN['seeds'][0], head=head, mode=mode, value=value)
            selected.append(dict(unit=unit, val_mae=expected))
            if head != 'HYB':
                model = residual_model(arrays, unit, evaluate.CONFIG, evaluate.HYBN_CONFIG['residual_widths']['walmart'], 'cpu')
                states[head] = {k: v.detach().clone() for k, v in model.state_dict().items()}
        with mock.patch.object(evaluate, 'CELLS', {key: cell}), mock.patch.object(evaluate, 'WEIGHTING', weights), mock.patch.object(
                evaluate, 'load_cell', return_value=arrays), mock.patch.object(
                evaluate, 'load_checkpoint', side_effect=lambda row: states[row['unit']['head']]):
            evaluate.representative_checks(dict(rows=selected), {})

    def test_timing_runs_ten_complete_passes(self):
        arrays = np.arange(260)
        sizes = []
        result = time_passes(lambda block: sizes.append(len(block)), arrays, 'cpu')
        self.assertEqual(sizes, [128, 128, 4]*10)
        self.assertEqual(len(result['seconds']), 7)
        self.assertEqual(result['origins'], 260)
        verify_timing(dict(unit='fixture', **result), 'fixture', 'cpu')
        with self.assertRaisesRegex(ValueError, 'different unit'):
            verify_timing(dict(unit='wrong', **result), 'fixture', 'cpu')
