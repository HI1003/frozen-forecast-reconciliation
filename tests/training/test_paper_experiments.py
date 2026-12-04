"""Protocol coverage, immutable IO and synthetic end-to-end paper experiments."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest import TestCase, mock

import numpy as np
import torch
from scripts.reconciliation import protocol as P, storage as A
from scripts.reconciliation import run_bu_td_and_baselines as R
from src.data.hierarchy import Hierarchy


def score(u,**kw):
    info=dict(best_val=1.,selected_val_l1=1.,best_epoch=2,parameters=100,
              val_coherence_fraction=.01,feasible=True,val_coh_nmae=1.)
    info.update(kw)
    return dict(unit=u,info=info,base_val_l1=2.,test_used=False)


class PaperProtocol(TestCase):

    @classmethod
    def setUpClass(cls):
        cls.grid=P.core_grid()
        cls.rows=[score(u) for u in cls.grid]
        cls.core=P.select(cls.grid,cls.rows)

    def test_full_candidate_and_selected_counts(self):
        from collections import Counter
        self.assertEqual(Counter(u['kind'] for u in self.grid),
            dict(mlp=3888,head=216,rf=324,lightgbm=324,fixed=108,elasso=252))
        self.assertEqual(len({P.unit_id(u) for u in self.grid}),5112)
        self.assertEqual(len(self.core['units']),408)

    def test_bun_config_sets_the_search_for_bun_and_its_direct_control(self):
        changed = dict(architecture_ids=['w64-l1'], weight_decays=[0.01])
        with mock.patch.dict(P.OPTIONS, {'BUN': changed}):
            candidates = P.core_grid()
        for method in ('BUN', 'bottom_mlp_plain'):
            units = [u for u in candidates if u['method']==method]
            self.assertEqual(len(units), 36)
            self.assertEqual({(u['architecture'], u['weight_decay']) for u in units}, {('w64-l1', 0.01)})
        self.assertEqual(sum(u['method']=='TDN' for u in candidates), 972)

    def test_all_architectures_share_eighteen_complete_validation_cells(self):
        ranks=[r for r in self.core['rankings'] if 'architecture' in r]
        self.assertEqual(len(ranks),2*4*9)
        self.assertTrue(all(len(r['units'])==18 for r in ranks))
        self.assertTrue(all(len({(u['base'],u['lead'],u['seed']) for u in r['units']})==18 for r in ranks))

    def test_incomplete_duplicate_unknown_and_denominator_drift_are_rejected(self):
        for rows in (self.rows[:-1],self.rows+self.rows[:1]):
            with self.assertRaises(ValueError):P.select(self.grid,rows)
        rows=deepcopy(self.rows);rows[0]['base_val_l1']=3.
        with self.assertRaisesRegex(ValueError,'denominator'):P.select(self.grid,rows)
        rows=deepcopy(self.rows);rows[0]['unit']['method']='unknown'
        with self.assertRaisesRegex(ValueError,'unknown'):P.select(self.grid,rows)
        rows=deepcopy(self.rows);rows[0]['test_used']=True
        with self.assertRaisesRegex(ValueError,'validation-only'):P.select(self.grid,rows)

    def test_mlp_tie_is_earlier_epoch_then_smaller_decay(self):
        u=next(u for u in self.grid if u['kind']=='mlp')
        a=score(dict(u,weight_decay=.01),best_epoch=1)
        b=score(dict(u,weight_decay=0),best_epoch=2)
        self.assertLess(P.inner_key(a),P.inner_key(b))
        b['info']['best_epoch']=1
        self.assertLess(P.inner_key(b),P.inner_key(a))

    def test_outer_tie_uses_parameter_count_before_architecture_id(self):
        rows=[deepcopy(r) for r in self.rows if r['unit']['dataset']=='walmart' and r['unit']['method']=='BUN']
        for r in rows:r['info']['parameters']=1 if r['unit']['architecture']=='w256-l3' else 100
        self.assertEqual(P.rank_architectures(rows)[0]['architecture'],'w256-l3')

    def test_baseline_shared_selection_ties(self):
        rf=[u for u in self.core['units'] if u['method']=='RF']
        self.assertEqual({u['candidate'] for u in rf},{'sqrt-leaf50'})
        lgb=[u for u in self.core['units'] if u['method']=='LightGBM']
        self.assertEqual({(u['trees'],u['leaves']) for u in lgb},{(150,15)})
        self.assertEqual({u['alpha'] for u in self.core['units'] if u['kind']=='elasso'},{1.})


class PaperLifecycle(TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.run=Path(self.temp.name)/'runs/paper/batch'
        self.run.mkdir(parents=True)
        A.write(self.run / 'run.json', {'schema': 2})
        S=np.array([[1.,1.],[1.,1.],[1.,1.],[1.,0.],[0.,1.]])
        h=Hierarchy(node_names=['top','mid1','mid2','a','b'],S=S,
            level_index=dict(top=np.array([0]),middle1=np.array([1]),middle2=np.array([2]),bottom=np.array([3,4])))
        rng=np.random.default_rng(8)
        self.data=SimpleNamespace(hierarchy=h,Y=rng.uniform(1,4,(40,2))@S.T,train_end=30,cfg={'freq':'D'})
        self.arrays={}
        for seg,n in [('train',16),('val',8),('test',6)]:
            self.arrays['ytrue_'+seg]=(rng.uniform(1,4,(n,2))@S.T)[:,:,None]
            self.arrays['yhat_'+seg]=self.arrays['ytrue_'+seg]+rng.normal(0,1,(n,5,1))
            self.arrays['origins_'+seg]=np.arange(n)
        self.u=P.unit('walmart','chronos2',1,42,'BUN','mlp',arm='bottom_mlp_residual',
            architecture='synthetic',hidden=[8],weight_decay=0.)

    def fit(self,u=None):
        from src.reconciliation.training import mlp_search_training
        arrays={k:v for k,v in self.arrays.items() if not k.endswith('_test')}
        # A synthetic two-epoch numerical run; public CLI exposes no budget override.
        with mock.patch.dict(mlp_search_training.P['training'],max_epochs=2,patience=2):
            return R.fit_candidate(self.run,u or self.u,self.data,arrays,'cpu')

    def freeze(self,u=None):
        A.freeze(self.run,dict(units=[u or self.u],test_used=False))

    def test_run_initialisation_binds_inputs(self):
        inputs = self.run / 'inputs.json'
        forecasts = self.run / 'reader.npz'
        forecasts.write_bytes(b'synthetic forecast file')
        forecasts.with_suffix('.meta.json').write_text('{}', encoding='utf-8')
        inputs.write_text(json.dumps({f'{d}/{b}': forecasts.name for d in P.DATASETS for b in P.BASES}),
                          encoding='utf-8')
        default_run = self.run / 'default'
        default_run.mkdir()
        default = A.initialise(default_run, inputs)
        self.assertEqual(A.verify_run(default_run), default)
        forecasts.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'changed frozen input'):
            A.verify_run(default_run)

    def test_synthetic_fit_reload_validation_matches_and_test_is_once(self):
        row=self.fit();self.assertEqual(row['info']['epochs_run'],2)
        predict=R.predictor(self.run,self.u,self.data,self.arrays,'cpu')
        pred=predict(self.arrays['yhat_val'][:,:,0])
        self.assertAlmostEqual(np.abs(pred-self.arrays['ytrue_val'][:,:,0]).mean(),row['info']['selected_val_l1'],places=5)
        np.testing.assert_array_equal(pred,predict(self.arrays['yhat_val'][:,:,0]))  # dropout off
        self.freeze();A.frozen_units(self.run,start=True,confirmed=True)
        with mock.patch.object(A,'load_pair',return_value=(self.data,self.arrays)) as loader:
            R.evaluate_candidate(self.run,self.u,{},'cpu')
            path = self.run.parent/'methods'/'BUN'/'test'/P.unit_id(self.u)
            self.assertEqual(A.scored_unit(self.run, self.u)['unit'], self.u)
            (path/'started.json').write_text('{}', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'start receipt changed'):
                A.scored_unit(self.run, self.u)
            self.assertEqual(loader.call_args.kwargs['segments'],('train','test'))
            with self.assertRaises(FileExistsError):R.evaluate_candidate(self.run,self.u,{},'cpu')
            self.assertEqual(loader.call_count,1)
        with self.assertRaises(ValueError):A.require_pretest(self.run)

    def test_missing_freeze_and_missing_confirmation_block_test(self):
        with self.assertRaises(ValueError):A.frozen_units(self.run,start=True)
        with self.assertRaises(FileNotFoundError):A.frozen_units(self.run,start=True,confirmed=True)
        self.assertFalse((self.run/'test.started.json').exists())

    def test_invalid_evaluation_command_does_not_close_training(self):
        self.fit();self.freeze()
        with mock.patch.object(A,'verify_run',return_value={}), mock.patch.object(R,'require_joint'), mock.patch.object(R,'ROOT',Path(self.temp.name)), mock.patch('sys.argv',
            ['run_bu_td_and_baselines.py','evaluate','--run',str(self.run),'--task','99999','--confirm-selection-frozen']):
            with self.assertRaisesRegex(ValueError,'outside grid'):R.main()
        self.assertFalse((self.run/'test.started.json').exists())

    def test_partial_candidate_cannot_resume_and_completed_one_can(self):
        folder=A.candidate_dir(self.run,self.u);folder.mkdir(parents=True)
        with self.assertRaises(FileNotFoundError):self.fit()
        self.assertFalse((folder/'weights.pt').exists())

    def test_frozen_checkpoint_and_selection_tampering_fail(self):
        self.fit();self.freeze();A.frozen_units(self.run,start=True,confirmed=True)
        (self.run/'selection.json').write_text('{}')
        with self.assertRaises((ValueError,KeyError)):A.frozen_units(self.run)
        (A.candidate_dir(self.run,self.u)/'weights.pt').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'changed candidate'):R.predictor(self.run,self.u,self.data,self.arrays,'cpu')

    def test_same_completed_candidate_does_not_train_twice(self):
        first=self.fit()
        with mock.patch('src.reconciliation.training.mlp_search_training.fit',side_effect=AssertionError('duplicate fit')):
            self.assertEqual(self.fit(),first)

    def test_elasso_continuation_requires_previous_path_and_preserves_solver(self):
        from src.reconciliation.baseline.elasso_adapted.model import prepare,solve,protocol
        grid=[u for u in P.core_grid() if u['kind']=='elasso' and (u['dataset'],u['base'],u['lead'])==('walmart','chronos2',1)]
        a,b=grid[:2];self.fit(a);row=self.fit(b)
        folder=A.candidate_dir(self.run,b)
        with np.load(A.candidate_dir(self.run,a)/'coefficients.npz') as z:previous=z['G']
        expected,_=solve(prepare(self.arrays['yhat_train'][:,:,0],self.arrays['ytrue_train'][:,:,0],self.data.hierarchy.S),b['alpha'],previous,
                         **protocol()['solver'])
        with np.load(folder/'coefficients.npz') as z:np.testing.assert_array_equal(z['G'],expected)
        self.assertTrue(row['info']['converged'])

    def test_immutable_json_and_complete_receipt(self):
        A.write(self.run/'one.json',{'x':1})
        with self.assertRaises(FileExistsError):A.write(self.run/'one.json',{'x':2})
        with self.assertRaises(ValueError):A.write(self.run/'nan.json',{'x':float('nan')})
        self.assertFalse((self.run/'nan.json').exists())

    def test_base_loader_requests_no_test_arrays(self):
        record={'inputs':{'walmart/chronos2':'reader.npz'}}
        self.data.eval_steps = P.LEADS['walmart']
        with mock.patch('src.data.datasets.load_dataset',return_value=self.data),mock.patch('src.support.storage.forecasts.load_base_forecasts',return_value={}) as loader:
            A.load_pair(record,'walmart','chronos2')
        self.assertEqual(loader.call_args.kwargs['segments'],('train','val'))

    def test_rf_serialized_bottom_models_preserve_validation_predictions(self):
        from src.reconciliation.baseline.random_forest import model as rf
        from tests.baseline.test_random_forest import StubForest
        u=P.unit('walmart','chronos2',1,42,'RF','rf',candidate='sqrt-leaf50')
        original=rf.fit_validation
        with mock.patch.object(rf,'fit_validation',side_effect=lambda *a,**kw:original(*a,**kw,factory=StubForest)):
            row=self.fit(u)
        pred=R.predictor(self.run,u,self.data,self.arrays,'cpu')(self.arrays['yhat_val'][:,:,0])
        self.assertAlmostEqual(np.abs(pred-self.arrays['ytrue_val'][:,:,0]).mean(),row['info']['selected_val_l1'])
        np.testing.assert_allclose(pred,pred[:,self.data.hierarchy.bottom_idx]@self.data.hierarchy.S.T)

