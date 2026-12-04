"""Linear correction around the learned hybrid anchor."""

from torch import nn

from ..common import ReconciliationHead


class HYBL(ReconciliationHead):
    """Correct the bottom forecasts linearly and reconstruct all nodes."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.mapping = nn.Linear(self.n, self.m)
        nn.init.zeros_(self.mapping.weight)
        nn.init.zeros_(self.mapping.bias)

    def forward(self, raw, anchor_bottom):
        correction = self.mapping(self._norm(raw)) * self.x_std[self.bottom_idx]
        return self._reconstruct(self._clip(anchor_bottom + correction))
