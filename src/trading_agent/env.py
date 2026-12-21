"""Multi-asset portfolio trading environment (Gymnasium API)."""
from __future__ import annotations

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

from .config import BUY, SELL, Config


class TradingEnv(gym.Env):
    """Each step the agent picks BUY / SELL / HOLD for every ticker.

    * Observation: 13 features x N tickers for the current day.
    * Reward: one-step portfolio return, minus a penalty once the drawdown from
      the running peak exceeds ``cfg.drawdown_threshold``.
    """

    metadata = {"render_modes": []}

    def __init__(self, df: pd.DataFrame, cfg: Config):
        super().__init__()
        self.df = df.reset_index(drop=True)
        self.cfg = cfg
        self.tickers = cfg.tickers
        self.feature_cols = [f"{t}_{f}" for t in self.tickers for f in cfg.features]
        self._features = self.df[self.feature_cols].to_numpy(dtype=np.float32)
        self._prices = self.df[[f"{t}_Close" for t in self.tickers]].to_numpy(dtype=np.float64)

        self.action_space = spaces.MultiDiscrete([3] * len(self.tickers))
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(cfg.obs_size,), dtype=np.float32)

    # ------------------------------------------------------------------ helpers
    def _obs(self) -> np.ndarray:
        return self._features[self.current_step].copy()

    def _portfolio_value(self) -> float:
        return float(self.balance + self.shares @ self._prices[self.current_step])

    def _take_action(self, actions: np.ndarray) -> None:
        prices = self._prices[self.current_step]
        for i, action in enumerate(actions):
            price = prices[i]
            if action == BUY:
                qty = self.balance // price
                if qty > 0:
                    self.shares[i] += qty
                    self.balance -= qty * price
                    self.trade_log.append((self.current_step, self.tickers[i], "buy", price, qty))
            elif action == SELL and self.shares[i] > 0:
                self.balance += self.shares[i] * price
                self.trade_log.append((self.current_step, self.tickers[i], "sell", price, self.shares[i]))
                self.shares[i] = 0

    # --------------------------------------------------------------- gym API
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self.current_step = 0
        self.balance = self.cfg.initial_balance
        self.shares = np.zeros(len(self.tickers))
        self.net_worth = self.prev_net_worth = self.max_net_worth = self.cfg.initial_balance
        self.trade_log: list[tuple] = []
        return self._obs(), {}

    def step(self, action):
        self._take_action(np.asarray(action))
        self.current_step += 1
        self.net_worth = self._portfolio_value()

        reward = (self.net_worth - self.prev_net_worth) / self.prev_net_worth if self.prev_net_worth > 0 else 0.0
        self.max_net_worth = max(self.max_net_worth, self.net_worth)
        drawdown = max(0.0, (self.max_net_worth - self.net_worth) / self.max_net_worth)
        if drawdown > self.cfg.drawdown_threshold:
            reward -= drawdown * self.cfg.drawdown_penalty
        self.prev_net_worth = self.net_worth

        terminated = self.current_step >= len(self.df) - 1
        info = {"net_worth": self.net_worth, "drawdown": drawdown}
        return self._obs(), float(reward), terminated, False, info
