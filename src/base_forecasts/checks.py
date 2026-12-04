"""Numerical comparison of two frozen base forecasts."""

import numpy as np


def assert_forecasts_distinct(a: np.ndarray, b: np.ndarray,
                              *, where: str) -> float:
    """Reject copied or numerically indistinguishable main-base forecasts."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"{where}: forecast shapes differ: {a.shape} vs {b.shape}")
    diff = float(np.abs(a - b).mean())
    scale = max(1.0, float(np.abs(a).mean()), float(np.abs(b).mean()))
    if not np.isfinite(diff) or diff <= 1e-10 * scale:
        raise ValueError(
            f"{where}: main base forecasts are copied or numerically "
            f"indistinguishable (mean difference={diff}, scale={scale})"
        )
    return diff
