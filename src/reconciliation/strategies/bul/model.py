"""Linear bottom-up correction."""

from torch import nn

from ..common import ReconciliationHead


class BUL(ReconciliationHead):
    """Learned linear residual on the bottom slice, zero-initialised: the
    initial map is exactly classical BU and weight decay shrinks back to it."""

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.delta = nn.Linear(self.m, self.m)
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)

    def bottom(self, yhat):
        xb = self._norm(yhat)[:, self.bottom_idx]
        return self._clip(yhat[:, self.bottom_idx] + self.delta(xb) * self.x_std[self.bottom_idx])
