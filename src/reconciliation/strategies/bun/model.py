"""Nonlinear bottom-up correction."""

from ..common import ReconciliationHead, _mlp


class BUN(ReconciliationHead):
    """Nonlinear residual correction of the bottom slice."""

    def __init__(self, *args, hidden=(256, 128), dropout=0.1, **kw):
        super().__init__(*args, **kw)
        self.mlp = _mlp(self.m, self.m, list(hidden), dropout)

    def bottom(self, yhat):
        xb = self._norm(yhat)[:, self.bottom_idx]
        delta = self.mlp(xb) * self.x_std[self.bottom_idx]
        return self._clip(yhat[:, self.bottom_idx] + delta)
