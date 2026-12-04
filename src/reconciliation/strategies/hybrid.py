"""HYB learned layer weighting and the HYBL and HYBN residual strategies."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .common import ReconciliationHead, _mlp


def _feature_indices(batch):
    bottom = batch['bottom_idx']
    S = batch['S']
    aggregate = np.flatnonzero(~np.isin(np.arange(len(S)), bottom))
    level_features = []
    for level in range(3):
        nodes = np.flatnonzero(batch['level_codes'] == level)
        membership = S[nodes]
        if not np.array_equal(membership.sum(axis=0), np.ones(len(bottom))):
            raise ValueError('Each bottom series must have one ancestor per level')
        ancestor = nodes[membership.argmax(axis=0)]
        level_features.append(len(S) + np.searchsorted(aggregate, ancestor))
    return np.stack((bottom, *level_features), axis=1)


class HYB(nn.Module):
    """Learn input-dependent weights for the four hierarchy levels."""

    def __init__(self, dim, leaves, indices):
        super().__init__()
        self.hidden = nn.Linear(dim, 32)
        nn.init.zeros_(self.hidden.bias)
        self.shared = nn.Linear(32, 4, bias=False)
        nn.init.zeros_(self.shared.weight)
        self.preference = nn.Parameter(torch.zeros(leaves, 4))
        self.register_buffer('local_indices', torch.from_numpy(indices), persistent=False)
        self.local_hidden = nn.Linear(36, 8)
        nn.init.zeros_(self.local_hidden.bias)
        self.local_out = nn.Linear(8, 4, bias=False)
        nn.init.zeros_(self.local_out.weight)

    def forward(self, features):
        hidden = torch.tanh(self.hidden(features))
        local = features[:, self.local_indices]
        # Split the affine map to avoid materializing copies of the shared features.
        weight = self.local_hidden.weight
        common = F.linear(hidden, weight[:, :32], self.local_hidden.bias)
        loc = F.linear(local, weight[:, 32:])
        local = torch.tanh(common[:, None, :] + loc)
        dynamic = self.local_out(local)
        logits = self.preference + self.shared(hidden)[:, None, :]
        return (logits + (dynamic - dynamic.mean(dim=1, keepdim=True))).softmax(dim=-1)


def build_hyb(batch):
    return HYB(batch['x_train'].shape[1], batch['S'].shape[1], _feature_indices(batch))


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
