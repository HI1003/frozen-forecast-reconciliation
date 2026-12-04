"""Load tunable strategy options from the corresponding model directory."""

import json
import math
from pathlib import Path

STRATEGY_DIR = Path(__file__).resolve().parent / 'strategies'
TUNABLE = ('BUL', 'BUN', 'TDL', 'TDN', 'HYB', 'HYBL', 'HYBN')


def strategy_settings(method):
    if method not in TUNABLE:
        raise ValueError(f'No search configuration for {method}')
    file = STRATEGY_DIR / method.lower() / 'config.json'
    settings = json.loads(file.read_text(encoding='utf-8'))
    decays = settings['weight_decays']
    if (not decays or any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in decays)
            or len(set(decays)) != len(decays)):
        raise ValueError(f'{method}: weight_decays must contain distinct finite nonnegative values')
    return settings
