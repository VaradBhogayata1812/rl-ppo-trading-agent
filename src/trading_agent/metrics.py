"""Performance metrics for an equity curve."""
from __future__ import annotations

import numpy as np

TRADING_DAYS = 252


def summarise(net_worths: list[float] | np.ndarray, initial_balance: float) -> dict[str, float]:
    nw = np.asarray(net_worths, dtype=float)
    returns = np.diff(nw) / nw[:-1]
    peak = np.maximum.accumulate(nw)
    std = returns.std()
    return {
        "final_value": float(nw[-1]),
        "net_profit": float(nw[-1] - initial_balance),
        "total_return_pct": float((nw[-1] / initial_balance - 1) * 100),
        "sharpe_ratio": float(returns.mean() / std * np.sqrt(TRADING_DAYS)) if std > 0 else 0.0,
        "max_drawdown_pct": float(((peak - nw) / peak).max() * 100),
    }
