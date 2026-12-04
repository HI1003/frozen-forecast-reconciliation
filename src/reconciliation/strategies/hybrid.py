"""Residual corrections around the fitted HYB bottom forecasts."""

from torch import nn

from .common import ReconciliationHead, _mlp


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


class HYBN(ReconciliationHead):
    """Correct all nodes with an MLP and allow relaxed coherence."""

    def __init__(self, *args, hidden=(256, 128), dropout=.1, **kwargs):
        super().__init__(*args, **kwargs)
        self.coherent_by_construction = False
        self.mapping = _mlp(self.n, self.n, list(hidden), dropout)

    def forward(self, raw, anchor_bottom):
        correction = self.mapping(self._norm(raw)) * self.x_std
        return self._clip(self._reconstruct(anchor_bottom) + correction)
