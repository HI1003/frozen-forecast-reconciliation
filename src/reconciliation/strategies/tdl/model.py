"""Linear top-down correction."""

from ..top_down import AlignedTD


class TDL(AlignedTD):
    """Linear correction of TD allocation logits from standardized (T, q)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, nonlinear=False, **kwargs)
