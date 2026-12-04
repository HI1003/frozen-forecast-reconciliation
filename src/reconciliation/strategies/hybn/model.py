"""Nonlinear correction around the learned hybrid anchor."""

from ..common import ReconciliationHead, _mlp


class HYBN(ReconciliationHead):
    """Correct all nodes with an MLP and allow relaxed coherence."""

    def __init__(self, *args, hidden=(256, 128), dropout=.1, **kwargs):
        super().__init__(*args, **kwargs)
        self.coherent_by_construction = False
        self.mapping = _mlp(self.n, self.n, list(hidden), dropout)

    def forward(self, raw, anchor_bottom):
        correction = self.mapping(self._norm(raw)) * self.x_std
        return self._clip(self._reconstruct(anchor_bottom) + correction)
