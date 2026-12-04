"""Scale and unit checks for the HYBN-epsilon Lagrangian (torch required)."""


import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

try:
    import torch
    TORCH = True
except ImportError:  # pragma: no cover
    TORCH = False


@unittest.skipUnless(TORCH, "torch not installed")
class TestHYBNEpsilonScale(unittest.TestCase):
    def setUp(self):
        from src.reconciliation.training.losses import _epsilon_lagrangian, _normalized_constraint
        self.lagrangian = _epsilon_lagrangian
        self.constraint = _normalized_constraint

    def test_penalty_is_zero_at_constraint_boundary(self):
        pred = torch.tensor(4.0)
        coh = torch.tensor(2.0)
        loss = self.lagrangian(
            pred, coh, lam=7.0, y_scale=100.0, eps_target=0.02
        )
        self.assertAlmostEqual(loss.item(), pred.item())

    def test_raw_lagrangian_scales_with_data_units(self):
        pred = torch.tensor(4.0)
        coh = torch.tensor(3.0)
        loss = self.lagrangian(
            pred, coh, lam=2.0, y_scale=100.0, eps_target=0.02
        )
        factor = 11.0
        scaled = self.lagrangian(
            pred * factor, coh * factor, lam=2.0,
            y_scale=100.0 * factor, eps_target=0.02,
        )
        self.assertAlmostEqual(scaled.item(), loss.item() * factor)

    def test_dual_residual_is_scale_invariant(self):
        residual = self.constraint(3.0, y_scale=100.0, eps_target=0.02)
        scaled = self.constraint(33.0, y_scale=1100.0, eps_target=0.02)
        self.assertAlmostEqual(residual, 0.01)
        self.assertAlmostEqual(residual, scaled)

    def test_budget_training_uses_supplied_learned_bottom_anchor(self):
        from scripts.reconciliation.learned_hyb.fit import fit_residual, residual_model
        from src.reconciliation.evaluation.metrics import coherence_nmae, coherence_scale
        from scripts.reconciliation.learned_hyb.fit import hierarchy

        summing = np.array([[1.,1.],[1.,1.],[1.,1.],[1.,0.],[0.,1.]])
        rng = np.random.default_rng(3)
        bottom = rng.uniform(1., 5., (24, 2))
        truth = bottom @ summing.T
        raw = truth + rng.normal(0., 0.2, truth.shape)
        raw[:, 0] += 1.0
        learned_bottom = (bottom * 1.1).astype(np.float32)
        arrays = dict(S=summing, bottom_idx=np.array([3, 4]), level_codes=np.array([0, 1, 2, 3, 3]),
                      node_names=np.array(['T', 'M1', 'M2', 'b0', 'b1']), raw_train=raw[:16],
                      raw_val=raw[16:], y_train=truth[:16], y_val=truth[16:])
        anchor = dict(train=learned_bottom[:16], val=learned_bottom[16:])
        unit = dict(head='HYBN', mode='budget', value='0.20', seed=42, decay=0.)
        config = dict(dropout=0., learning_rate=.001, patience=2, max_epochs=2, batch_size=8)
        state, info = fit_residual(arrays, anchor, unit, config, (8, 4),
                                   dict(rho=10., lambda_max=100.), device='cpu')
        head = residual_model(arrays, unit, config, (8, 4), 'cpu')
        head.load_state_dict(state, strict=True)
        head.eval()
        with torch.inference_mode():
            pred = head(torch.as_tensor(raw[16:], dtype=torch.float32), torch.as_tensor(anchor['val'])).numpy()
        tree = hierarchy(arrays)
        self.assertAlmostEqual(np.abs(pred-truth[16:]).mean(), info['val_mae'], places=5)
        actual = coherence_nmae(pred, tree, coherence_scale(truth[:16], tree))
        self.assertAlmostEqual(actual, info['val_coherence_pct'], places=5)
        self.assertEqual(info['feasible'], actual <= .20)
