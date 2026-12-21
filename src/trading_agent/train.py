"""Train the PPO agent and evaluate it on the held-out test period.

Usage:
    python -m trading_agent.train
    python -m trading_agent.train --timesteps 50000
"""
from __future__ import annotations

import argparse
import json
import logging
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from .config import Config
from .data import download_history, train_test_split
from .env import TradingEnv
from .metrics import summarise

log = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train(train_df, cfg: Config) -> PPO:
    set_seed(cfg.seed)
    env = DummyVecEnv([lambda: TradingEnv(train_df, cfg)])
    model = PPO(
        "MlpPolicy", env,
        learning_rate=cfg.learning_rate, clip_range=cfg.clip_range,
        seed=cfg.seed, verbose=1,
    )
    model.learn(total_timesteps=cfg.total_timesteps)
    Path(cfg.model_path).parent.mkdir(parents=True, exist_ok=True)
    model.save(cfg.model_path)
    return model


def evaluate(model: PPO, test_df, cfg: Config, out_dir: Path = Path("results")) -> dict:
    env = TradingEnv(test_df, cfg)
    obs, _ = env.reset(seed=cfg.seed)
    net_worths = [env.net_worth]
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, done, _, info = env.step(action)
        net_worths.append(info["net_worth"])

    stats = summarise(net_worths, cfg.initial_balance)
    stats["trades"] = dict(Counter((t[1], t[2]) for t in env.trade_log).most_common(10))
    stats["trades"] = {f"{k[0]} {k[1]}": v for k, v in stats["trades"].items()}

    out_dir.mkdir(exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(stats, indent=2))
    _plot_equity(net_worths, test_df, cfg, out_dir / "equity_curve.png")
    return stats


def _plot_equity(net_worths, test_df, cfg: Config, path: Path) -> None:
    import matplotlib.pyplot as plt

    # Equal-weight buy-and-hold benchmark over the same period.
    closes = test_df[[f"{t}_Close" for t in cfg.tickers]].to_numpy()
    benchmark = cfg.initial_balance * (closes / closes[0]).mean(axis=1)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(net_worths, label="PPO agent")
    ax.plot(benchmark[: len(net_worths)], label="Equal-weight buy & hold", linestyle="--")
    ax.set(title="Test-period equity curve", xlabel="Trading day", ylabel="Portfolio value ($)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--timesteps", type=int, default=None)
    p.add_argument("--eval-only", action="store_true", help="Load the saved model instead of training")
    args = p.parse_args()

    cfg = Config()
    if args.timesteps:
        cfg.total_timesteps = args.timesteps

    train_df, test_df = train_test_split(download_history(cfg), cfg)
    model = PPO.load(cfg.model_path) if args.eval_only else train(train_df, cfg)
    stats = evaluate(model, test_df, cfg)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
