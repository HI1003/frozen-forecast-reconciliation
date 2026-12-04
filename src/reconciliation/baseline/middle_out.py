"""Middle-out baselines anchored at the first or second intermediate layer."""

import numpy as np

from src.reconciliation.strategies.hybrid_allocation import LayerAllocation

MIDDLE_OUT_LEVELS = {'MO-L1': 'middle1', 'MO-L2': 'middle2'}


def prepare_middle_out(method, hierarchy):
    """Prepare a predictor that retains the requested intermediate layer."""
    if method not in MIDDLE_OUT_LEVELS:
        raise ValueError(f'Unknown middle-out method: {method}')
    level = MIDDLE_OUT_LEVELS[method]
    allocation = LayerAllocation(hierarchy.S, hierarchy.level_index)

    def predict(forecasts):
        bottom = allocation.bottom_from_level(forecasts, level)
        prediction = bottom @ allocation.S.T
        if not np.isfinite(prediction).all():
            raise ValueError('nonfinite reconstructed prediction')
        return prediction

    return predict
