"""Paper strategy names and the BU/TD construction and training functions."""
from .registry import HEAD_NAMES, LEARNABLE_HEADS, build_strategy, fit_strategy

__all__ = ['HEAD_NAMES', 'LEARNABLE_HEADS', 'build_strategy', 'fit_strategy']
