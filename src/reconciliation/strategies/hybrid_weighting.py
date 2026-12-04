"""Features and four-layer allocations for the learned HYB anchor."""
from dataclasses import dataclass

import numpy as np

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


def combine(weights, parts, summing):
    """Broadcast shared weights, mix in bottom space and aggregate."""
    return (weights * parts).sum(-1) @ summing.T
