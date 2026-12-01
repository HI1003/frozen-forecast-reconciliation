"""Validation-only weight configurations over the existing four HYB allocations."""
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from src.strategies.hybrid_allocation import LEVELS, layer_bottoms


def allocations(forecasts, hierarchy):
    parts, _ = layer_bottoms(forecasts, hierarchy.S, hierarchy.level_index)
    return np.stack([parts[level] for level in LEVELS], axis=-1)


@dataclass(frozen=True)
class Features:
    aggregate_idx: np.ndarray
    bottom_idx: np.ndarray
    aggregate_matrix: np.ndarray
    epsilon: np.ndarray
    mean: np.ndarray
    scale: np.ndarray

    def design(self, forecasts):
        raw = np.asarray(forecasts, dtype=np.float64)
        aggregate = np.maximum(raw[:, self.aggregate_idx], 0.0)
        bottom_sum = np.maximum(raw[:, self.bottom_idx], 0.0) @ self.aggregate_matrix.T
        ratio = np.log(aggregate + self.epsilon) - np.log(bottom_sum + self.epsilon)
        return np.concatenate((raw, ratio), axis=1)

    def transform(self, forecasts):
        return (self.design(forecasts) - self.mean) / self.scale

    @classmethod
    def fit(cls, forecasts, hierarchy, settings):
        aggregates = hierarchy.agg_idx
        median = np.median(np.maximum(forecasts[:, aggregates], 0.0), axis=0)
        epsilon = np.maximum(settings['epsilon_floor'], settings['epsilon_median_multiplier'] * median)
        matrix = hierarchy.S[aggregates]
        raw = cls(aggregates, hierarchy.bottom_idx, matrix, epsilon, 0.0, 1.0)
        train = raw.design(forecasts)
        std = train.std(axis=0)
        scale = np.where(std < settings['std_floor'], settings['std_replacement'], std)
        return cls(aggregates, hierarchy.bottom_idx, matrix, epsilon, train.mean(axis=0), scale)


class WeightNetwork(nn.Module):
    def __init__(self, n_features, n_bottom, structure, width):
        super().__init__()
        self.n_bottom = n_bottom
        self.hidden = nn.Linear(n_features, width)
        nn.init.zeros_(self.hidden.bias)
        self.shared = nn.Linear(width, 4, bias=structure == 'shared_dynamic')
        nn.init.zeros_(self.shared.weight)
        if self.shared.bias is not None:
            nn.init.zeros_(self.shared.bias)
        self.preference = None
        if structure != 'shared_dynamic':
            self.preference = nn.Parameter(torch.zeros(n_bottom, 4))
        self.series = None
        if structure == 'series_dynamic':
            self.series = nn.Linear(width, n_bottom * 4, bias=False)
            nn.init.zeros_(self.series.weight)

    def forward(self, features):
        hidden = torch.tanh(self.hidden(features))
        logits = self.shared(hidden).unsqueeze(1)
        if self.preference is not None:
            logits = logits + self.preference
        if self.series is not None:
            adjustment = self.series(hidden).reshape(len(features), self.n_bottom, 4)
            logits = logits + adjustment - adjustment.mean(dim=1, keepdim=True)
        return logits.softmax(dim=-1)


def combine(weights, parts, summing):
    """Broadcast shared weights, mix in bottom space and aggregate."""
    return (weights * parts).sum(-1) @ summing.T
