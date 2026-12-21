"""Smoke tests that run on synthetic prices (no network needed)."""
import numpy as np
import pandas as pd
from gymnasium.utils.env_checker import check_env

from trading_agent.config import BUY, HOLD, SELL, Config
from trading_agent.data import add_indicators
from trading_agent.env import TradingEnv
from trading_agent.metrics import summarise


def _synthetic(cfg: Config, days: int = 120, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frames = []
    for t in cfg.tickers:
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, days)))
        ohlcv = pd.DataFrame({
            "Open": close * (1 + rng.normal(0, 0.002, days)),
            "High": close * 1.01, "Low": close * 0.99, "Close": close,
            "Volume": rng.integers(1e5, 1e6, days).astype(float),
        })
        frames.append(add_indicators(ohlcv).add_prefix(f"{t}_"))
    return pd.concat(frames, axis=1).dropna()


def test_env_passes_gymnasium_checks():
    cfg = Config(tickers=["AAA", "BBB"])
    check_env(TradingEnv(_synthetic(cfg), cfg), skip_render_check=True)


def test_buy_then_sell_round_trip():
    cfg = Config(tickers=["AAA", "BBB"])
    env = TradingEnv(_synthetic(cfg), cfg)
    obs, _ = env.reset()
    assert obs.shape == (cfg.obs_size,)
    env.step([BUY, HOLD])
    assert env.shares[0] > 0 and env.balance < cfg.initial_balance
    env.step([SELL, HOLD])
    assert env.shares[0] == 0
    assert [t[2] for t in env.trade_log] == ["buy", "sell"]


def test_metrics():
    m = summarise([100, 110, 99, 120], initial_balance=100)
    assert round(m["total_return_pct"], 6) == 20
    assert round(m["max_drawdown_pct"], 6) == 10
