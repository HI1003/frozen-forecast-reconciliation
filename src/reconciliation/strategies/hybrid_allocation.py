"""Four-level allocations used by learned HYB and middle-out baselines."""
from __future__ import annotations

import numpy as np

LEVELS = ("top", "middle1", "middle2", "bottom")
EPS = 1e-8


def hierarchy_contract(S, level_index):
    """Require a binary, nested four-level tree, with each level a full cut.

    Row order may be arbitrary, but S's column order must match bottom_idx.
    This prevents silently treating an incomplete/overlapping group as a layer.
    """
    S = np.asarray(S, dtype=np.float64)
    if (S.ndim != 2 or min(S.shape) < 1 or not np.isfinite(S).all()
            or not np.isin(S, [0.0, 1.0]).all() or (S.sum(1) == 0).any()):
        raise ValueError("S must be a finite nonempty binary membership matrix")
    if set(level_index) != set(LEVELS):
        raise ValueError("exactly top, middle1, middle2 and bottom are required")
    indices = {}
    for level in LEVELS:
        raw = np.asarray(level_index[level])
        if (raw.ndim != 1 or raw.size == 0
                or not np.issubdtype(raw.dtype, np.integer)
                or (raw < 0).any() or (raw >= len(S)).any()):
            raise ValueError(f"invalid node indices for {level}")
        indices[level] = raw.astype(np.int64, copy=True)
        if not np.array_equal(S[raw].sum(0), np.ones(S.shape[1])):
            raise ValueError(f"{level} does not partition all bottom descendants")
    flat = np.concatenate(list(indices.values()))
    if len(flat) != len(S) or not np.array_equal(np.sort(flat), np.arange(len(S))):
        raise ValueError("level indices must cover every node exactly once")
    if len(indices["top"]) != 1 or not np.array_equal(S[indices["top"]], np.ones((1, S.shape[1]))):
        raise ValueError("one top node must cover all bottom nodes")
    if not np.array_equal(S[indices["bottom"]], np.eye(S.shape[1])):
        raise ValueError("bottom row order must match S columns")
    for upper, lower in zip(LEVELS[:-1], LEVELS[1:]):
        for child in S[indices[lower]]:
            parents = np.all(child <= S[indices[upper]], axis=1)
            if parents.sum() != 1:
                raise ValueError(f"{lower} must be nested within {upper}")
    return S.copy(), indices


def _input(x, S):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != len(S) or not np.isfinite(x).all():
        raise ValueError("forecasts must be finite (origins, all_nodes) values")
    return x


def _anchor_bottom(x, bottom, groups):
    result = np.zeros_like(bottom)
    for node, descendants in groups:
        positive = bottom[:, descendants]
        denominator = positive.sum(axis=1, keepdims=True)
        if not np.isfinite(denominator).all():
            raise ValueError("nonfinite descendant total; input magnitude overflowed")
        q = positive / np.maximum(denominator, EPS)
        zero = denominator[:, 0] <= EPS
        q[zero] = 1.0 / len(descendants)
        result[:, descendants] = np.maximum(x[:, node:node+1], 0.0) * q
    if not np.isfinite(result).all():
        raise ValueError("nonfinite allocation; input magnitude overflowed")
    return result


class LayerAllocation:
    """Validate hierarchy geometry once and retain each node's descendants."""

    def __init__(self, S, level_index):
        self.S, indices = hierarchy_contract(S, level_index)
        self.bottom_idx = indices["bottom"]
        self.groups = {level: tuple((node, np.flatnonzero(self.S[node])) for node in indices[level])
                       for level in LEVELS[:-1]}

    def components(self, forecasts):
        """Return allocated bottom forecasts in top-to-bottom layer order."""
        x = _input(forecasts, self.S)
        bottom = np.maximum(x[:, self.bottom_idx], 0.0)
        parts = [_anchor_bottom(x, bottom, self.groups[level]) for level in LEVELS[:-1]]
        return np.stack([*parts, bottom], axis=-1)

    def middle_out(self, forecasts, level):
        x = _input(forecasts, self.S)
        bottom = np.maximum(x[:, self.bottom_idx], 0.0)
        allocated = _anchor_bottom(x, bottom, self.groups[level])
        prediction = allocated @ self.S.T
        if not np.isfinite(prediction).all():
            raise ValueError("nonfinite reconstructed prediction")
        return prediction
