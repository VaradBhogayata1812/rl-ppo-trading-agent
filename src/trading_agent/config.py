"""Central configuration for the trading agent.

Everything that was hard-coded across the original experiment scripts lives here,
so training, evaluation and live trading always agree on the same universe and features.
"""
from __future__ import annotations

from dataclasses import dataclass, field

# 34-stock universe spanning seven sectors (as used in the MSc dissertation).
TICKERS: list[str] = [
    "AAPL", "MSFT", "NVDA", "GOOGL", "AMZN",  # Technology
    "JPM", "BAC", "GS", "MS", "V",            # Financials
    "JNJ", "PFE", "UNH", "ABT", "LLY",        # Healthcare
    "XOM", "CVX", "COP", "SLB", "BP",         # Energy
    "WMT", "MCD", "DIS", "KO", "PEP",         # Consumer
    "BA", "CAT", "GE", "MMM", "TSLA",         # Industrials & others
    "BABA", "TM", "SAP", "HMC",               # International
]

# 13 features per ticker: price/volume plus a curated set of `ta` indicators
# covering volume, volatility, trend, momentum and returns.
FEATURES: list[str] = [
    "Close",
    "Volume",
    "volume_obv",
    "volume_cmf",
    "volatility_atr",
    "volatility_bbw",
    "trend_macd",
    "trend_macd_signal",
    "trend_adx",
    "momentum_rsi",
    "momentum_ppo",
    "momentum_kama",
    "others_dlr",
]

# Discrete action per ticker.
BUY, SELL, HOLD = 0, 1, 2


@dataclass
class Config:
    tickers: list[str] = field(default_factory=lambda: list(TICKERS))
    features: list[str] = field(default_factory=lambda: list(FEATURES))
    start_date: str = "2019-01-01"
    end_date: str = "2024-01-01"
    train_split: float = 0.8

    # Environment
    initial_balance: float = 10_000.0
    drawdown_threshold: float = 0.05   # penalise drawdowns deeper than 5 %
    drawdown_penalty: float = 10.0     # reward -= drawdown * penalty

    # PPO
    total_timesteps: int = 250_000
    learning_rate: float = 3e-4
    clip_range: float = 0.2
    seed: int = 42

    # Live (paper) trading
    live_allocation: float = 0.2       # fraction of cash per buy order
    live_bar_timeframe: str = "1Min"
    live_bar_limit: int = 100
    live_poll_seconds: int = 60

    model_path: str = "models/ppo_trading"

    @property
    def obs_size(self) -> int:
        return len(self.tickers) * len(self.features)
