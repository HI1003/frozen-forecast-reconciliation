"""Nonlinear top-down correction."""

from ..top_down import AlignedTD


class TDN(AlignedTD):
    """MLP correction of TD allocation logits from standardized (T, q)."""

    def __init__(self, *args, hidden=(256, 128), dropout=.1, **kwargs):
        super().__init__(*args, nonlinear=True, hidden=hidden, dropout=dropout, **kwargs)
