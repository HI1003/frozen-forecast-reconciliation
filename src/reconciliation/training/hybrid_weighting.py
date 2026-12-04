"""Keep the earliest validation-loss minimum for the learned HYB anchor."""

from dataclasses import dataclass

import numpy as np


@dataclass
class EarlyStop:
    patience: int
    best: float = float('inf')
    best_epoch: int = 0
    stop_epoch: int | None = None
    state: dict | None = None

    def observe(self, epoch, loss, model):
        if self.stop_epoch is not None:
            return
        if not np.isfinite(loss):
            raise ValueError(f'nonfinite validation loss at epoch {epoch}')
        if loss < self.best:
            self.best = loss
            self.best_epoch = epoch
            self.state = {key: value.detach().cpu().clone()
                          for key, value in model.state_dict().items()}
        if epoch - self.best_epoch >= self.patience:
            self.stop_epoch = epoch
