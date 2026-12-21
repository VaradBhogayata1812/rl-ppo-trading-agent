"""Market data download and feature engineering."""
from __future__ import annotations

import logging

import pandas as pd
from ta import add_all_ta_features

from .config import Config

log = logging.getLogger(__name__)

OHLCV = ["Open", "High", "Low", "Close", "Volume"]


def add_indicators(ohlcv: pd.DataFrame) -> pd.DataFrame:
    """Clean an OHLCV frame and append every `ta` indicator."""
    df = ohlcv[OHLCV].ffill().bfill().dropna()
    df = add_all_ta_features(df, open="Open", high="High", low="Low", close="Close", volume="Volume")
    return df.ffill().bfill().dropna()


def _flatten_yf_columns(df: pd.DataFrame) -> pd.DataFrame:
    # Newer yfinance versions return a (field, ticker) MultiIndex even for one ticker.
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df


def download_history(cfg: Config) -> pd.DataFrame:
    """Download daily history for every ticker and return one wide frame.

    Columns are prefixed per ticker, e.g. ``AAPL_Close``, ``AAPL_momentum_rsi``.
    """
    import yfinance as yf

    frames = []
    for ticker in cfg.tickers:
        raw = yf.download(ticker, start=cfg.start_date, end=cfg.end_date, progress=False, auto_adjust=False)
        if raw.empty:
            log.warning("No data for %s, skipping", ticker)
            continue
        frames.append(add_indicators(_flatten_yf_columns(raw)).add_prefix(f"{ticker}_"))

    data = pd.concat(frames, axis=1).ffill().bfill().dropna()
    log.info("Built dataset: %d rows x %d columns", *data.shape)
    return data


def train_test_split(data: pd.DataFrame, cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chronological split (no shuffling, to avoid look-ahead bias)."""
    cut = int(cfg.train_split * len(data))
    return data.iloc[:cut], data.iloc[cut:]
