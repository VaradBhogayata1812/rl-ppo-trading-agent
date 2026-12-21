"""Run the trained agent against Alpaca's PAPER trading API.

Credentials are read from the environment (see .env.example); nothing is hard-coded.

Usage:
    python -m trading_agent.live
"""
from __future__ import annotations

import logging
import os
import time

import numpy as np
from stable_baselines3 import PPO

from .config import BUY, SELL, Config
from .data import add_indicators

log = logging.getLogger(__name__)

PAPER_URL = "https://paper-api.alpaca.markets"


def connect():
    import alpaca_trade_api as tradeapi

    key, secret = os.getenv("ALPACA_API_KEY"), os.getenv("ALPACA_API_SECRET")
    if not key or not secret:
        raise SystemExit("Set ALPACA_API_KEY and ALPACA_API_SECRET (see .env.example).")
    return tradeapi.REST(key, secret, os.getenv("ALPACA_BASE_URL", PAPER_URL), api_version="v2")


def latest_features(api, ticker: str, cfg: Config) -> tuple[np.ndarray, float] | None:
    """Return (13 features, last close) for one ticker from recent minute bars."""
    bars = api.get_bars(ticker, cfg.live_bar_timeframe, limit=cfg.live_bar_limit).df.sort_index()
    if bars.empty:
        return None
    bars = bars.rename(columns=str.capitalize)
    df = add_indicators(bars)
    if df.empty:
        return None
    row = df.iloc[-1]
    return row[cfg.features].to_numpy(dtype=np.float32), float(row["Close"])


def run(cfg: Config) -> None:
    api = connect()
    model = PPO.load(cfg.model_path)
    n_feat = len(cfg.features)

    while True:
        cash = float(api.get_account().cash)
        held = {p.symbol: int(float(p.qty)) for p in api.list_positions()}

        # Keep each ticker in its fixed slot; zero-fill tickers with no data so the
        # observation stays aligned with what the model was trained on.
        obs = np.zeros(cfg.obs_size, dtype=np.float32)
        prices: dict[str, float] = {}
        for i, ticker in enumerate(cfg.tickers):
            result = latest_features(api, ticker, cfg)
            if result is None:
                log.warning("No usable bars for %s", ticker)
                continue
            obs[i * n_feat:(i + 1) * n_feat], prices[ticker] = result

        actions, _ = model.predict(obs, deterministic=True)

        for ticker, action in zip(cfg.tickers, actions):
            if ticker not in prices:
                continue
            if action == BUY:
                qty = int((cash * cfg.live_allocation) // prices[ticker])
                if qty > 0:
                    _order(api, ticker, qty, "buy")
            elif action == SELL and held.get(ticker, 0) > 0:
                _order(api, ticker, held[ticker], "sell")

        time.sleep(cfg.live_poll_seconds)


def _order(api, symbol: str, qty: int, side: str) -> None:
    try:
        api.submit_order(symbol=symbol, qty=qty, side=side, type="market", time_in_force="gtc")
        log.info("%s %d %s", side.upper(), qty, symbol)
    except Exception as exc:  # alpaca_trade_api.rest.APIError
        log.error("Failed to %s %s: %s", side, symbol, exc)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    run(Config())


if __name__ == "__main__":
    main()
