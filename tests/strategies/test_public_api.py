"""Public final-paper factory contracts, independent of cluster orchestration."""
import unittest
from pathlib import Path
import numpy as np
import torch

from src.data.hierarchy import load_hierarchy
from src.reconciliation.strategies import HEAD_NAMES, build_strategy, fit_strategy
from src.reconciliation.training.hyb_family import residual_model
from src.reconciliation.training.head_training import HeadTrainConfig

ROOT = Path(__file__).resolve().parents[2]


class PublicStrategies(unittest.TestCase):
    def setUp(self):
        self.hierarchy = load_hierarchy(ROOT/'Data/Walmart_4level')
        self.rng = np.random.default_rng(51)
        self.train = self.rng.uniform(1,20,(16,self.hierarchy.n))
        self.x = self.rng.uniform(1,20,(7,self.hierarchy.n))

    def test_bu_td_family_is_coherent_and_nonnegative(self):
        for name in HEAD_NAMES[:6]:
            with self.subTest(strategy=name):
                model=build_strategy(name,self.hierarchy,self.train,hidden=(8,),dropout=0).eval()
                family = 'bottom_up' if name in ('BU','BUL','BUN') else 'top_down' if name in ('TD','TDL','TDN') else 'hybrid'
                self.assertEqual(type(model).__name__,name)
                self.assertEqual(type(model).__module__,'src.reconciliation.strategies.'+family)
                y=model(torch.tensor(self.x,dtype=torch.float32)).detach().numpy()
                self.assertTrue(np.isfinite(y).all() and (y>=0).all())
                self.assertEqual(model.coherent_by_construction,name!='HYBN')
                if name!='HYBN':
                    np.testing.assert_allclose(y,y[:,self.hierarchy.bottom_idx]@self.hierarchy.S.T,rtol=1e-5,atol=1e-5)

    def test_hybrid_residuals_start_at_the_supplied_learned_anchor(self):
        tree = self.hierarchy
        arrays = dict(raw_train=self.train, S=tree.S, bottom_idx=tree.bottom_idx,
                      node_names=np.asarray(tree.node_names), level_codes=np.zeros(tree.n, dtype=int))
        for code, level in enumerate(('top', 'middle1', 'middle2', 'bottom')):
            arrays['level_codes'][tree.level_index[level]] = code
        bottom = torch.tensor(self.rng.uniform(2, 7, (len(self.x), tree.m)), dtype=torch.float32)
        raw = torch.as_tensor(self.x, dtype=torch.float32)
        expected = bottom @ torch.as_tensor(tree.S.T, dtype=torch.float32)
        for name in ('HYBL', 'HYBN'):
            model = residual_model(arrays, {'head': name}, {'dropout': 0}, (8,), 'cpu').eval()
            self.assertEqual(model.coherent_by_construction, name == 'HYBL')
            torch.testing.assert_close(model(raw, bottom), expected)

    def test_top_down_never_uses_intermediate_forecasts(self):
        changed=self.x.copy()
        changed[:,np.r_[self.hierarchy.level_index['middle1'],self.hierarchy.level_index['middle2']]]+=1000
        for name in ('TD','TDL','TDN'):
            model=build_strategy(name,self.hierarchy,self.train,hidden=(8,),dropout=0).eval()
            for p in model.parameters():p.data.add_(.01)
            torch.testing.assert_close(model(torch.tensor(self.x,dtype=torch.float32)),model(torch.tensor(changed,dtype=torch.float32)))

    def test_one_epoch_fit_restores_identical_checkpoint_predictions(self):
        targets=self.rng.uniform(1,20,(16,self.hierarchy.m))@self.hierarchy.S.T
        truth=self.rng.uniform(1,20,(7,self.hierarchy.m))@self.hierarchy.S.T
        cfg=HeadTrainConfig(hidden=(8,),dropout=0,max_epochs=1,patience=1,device='cpu')
        model,info=fit_strategy('BUL',self.hierarchy,self.train,targets,self.x,truth,cfg)
        restored=build_strategy('BUL',self.hierarchy,self.train,hidden=(8,),dropout=0)
        restored.load_state_dict(model.state_dict(),strict=True)
        model.eval();restored.eval()
        torch.testing.assert_close(model(torch.tensor(self.x,dtype=torch.float32)),restored(torch.tensor(self.x,dtype=torch.float32)))
        self.assertEqual(info['best_epoch'],1)

    def test_unknown_strategy_and_bad_training_shape_fail(self):
        with self.assertRaises(ValueError):build_strategy('unknown',self.hierarchy,self.train)
        with self.assertRaises(ValueError):build_strategy('BUN',self.hierarchy,self.train[:,:-1])


if __name__=='__main__':unittest.main()
