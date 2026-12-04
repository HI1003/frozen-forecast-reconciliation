"""Bottom-up reconciliation anchor."""

from .common import ReconciliationHead


class BU(ReconciliationHead):
    def bottom(self, yhat):
        return self._clip(yhat[:, self.bottom_idx])
