# RL PPO Trading Agent

A reinforcement-learning agent that manages a **34-stock, 7-sector portfolio** with **Proximal Policy Optimization (PPO)**. It is trained on daily market data with technical indicators and deployed to **Alpaca paper trading** for real-time execution.

Built for my MSc dissertation in Data Science and Engineering at the University of Dundee (*"Making of a Machine Learning Model for Trading"*).

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Stable-Baselines3](https://img.shields.io/badge/Stable--Baselines3-PPO-4B8BBE)
![Gymnasium](https://img.shields.io/badge/Gymnasium-env-0081A5)
![Alpaca](https://img.shields.io/badge/Alpaca-paper%20trading-FFD700)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

---

## How it works

```mermaid
flowchart LR
    A[yfinance<br/>daily OHLCV<br/>34 tickers] --> B[Feature engineering<br/>13 indicators per ticker<br/>`ta` library]
    B --> C[TradingEnv<br/>Gymnasium<br/>442-dim observation]
    C <--> D[PPO agent<br/>Stable-Baselines3<br/>MLP policy]
    D --> E[Backtest<br/>Sharpe, drawdown,<br/>equity curve]
    D --> F[Live loop<br/>Alpaca paper API<br/>1-min bars]
```

| Component | Design |
|---|---|
| **Universe** | 34 large caps across Technology, Financials, Healthcare, Energy, Consumer, Industrials and International |
| **Observation** | 13 features × 34 tickers = 442 values: close, volume, OBV, CMF, ATR, Bollinger width, MACD and signal, ADX, RSI, PPO, KAMA, daily log return |
| **Action space** | `MultiDiscrete([3] × 34)`: **Buy / Sell / Hold** chosen independently for every stock, every day |
| **Reward** | One-step portfolio return, **minus a drawdown penalty** (`10 × drawdown`) once the drawdown from peak exceeds 5%, which teaches the agent to manage risk as well as chase return |
| **Training** | PPO, 250k timesteps, lr 3e-4, clip 0.2, fixed seeds for reproducibility; chronological 80/20 train/test split (no look-ahead) |
| **Deployment** | Pulls recent minute bars from Alpaca, rebuilds the same features, and places market orders with 20% cash allocation per buy |

## Results

The agent trained on four years of data (2019–2022) and was tested on **one unseen year** (the final 20%), starting with **$10,000**.

| Metric | Result |
|---|---|
| **Net profit** | **$7,414.18 (+74.1%)** |
| **Sharpe ratio** (annualised) | **1.93** |
| **Max drawdown** | **18%** |

<p align="center"><img src="docs/equity_curve.png" width="520" alt="Test-period equity curve"></p>

### Hyperparameter tuning

All runs use learning rate 3e-4.

| Clip range | Timesteps | Net profit | Sharpe | Max DD |
|---|---|---|---|---|
| 0.20 | 100k | $695 | 0.42 | 29% |
| 0.23 | 100k | $5,350 | 1.86 | 30% |
| 0.25 | 150k | −$383 | −0.07 | 31% |
| 0.25 | 200k | $5,668 | 1.86 | 19% |
| 0.25 | 250k | $5,668 | 1.86 | 19% |
| **0.20** | **250k** | **$7,414** | **1.93** | **18%** |

### Effect of the drawdown penalty

These two runs use the same settings. On the left the reward is portfolio return only; on the right it includes the drawdown penalty. With the penalty, net profit rose from $3,592 to $4,571 and max drawdown fell from 16% to 15%. The Sharpe ratio dipped slightly, from 1.54 to 1.44.

<p align="center"><img src="docs/reward_penalty_comparison.png" width="820" alt="Equity curves without (left) and with (right) the drawdown penalty"></p>

> In the dissertation runs, max drawdown is measured relative to the starting balance. This refactor reports the standard peak-to-trough percentage, so fresh runs can differ slightly. Results come from a single test year with no transaction costs and are not a guarantee of future performance.

### Paper trading

The trained model was connected to Alpaca's paper-trading API and placed live orders successfully. On the free data tier, quotes arrive about 15 minutes late, so live decisions are made on stale prices. A real-time data feed is the main limit on live performance.

## Project structure

```
src/trading_agent/
├── config.py    # tickers, features, hyper-parameters (single source of truth)
├── data.py      # download + indicator pipeline
├── env.py       # Gymnasium multi-asset trading environment
├── metrics.py   # return, Sharpe, max drawdown
├── train.py     # train + backtest + equity-curve plot
└── live.py      # Alpaca paper-trading loop
tests/           # environment and metric tests on synthetic data (no network)
```

## Quick start

```bash
git clone https://github.com/VaradBhogayata1812/rl-ppo-trading-agent.git
cd rl-ppo-trading-agent
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

pytest                                         # sanity checks
python -m trading_agent.train                  # train + evaluate (writes models/ and results/)
python -m trading_agent.train --timesteps 20000  # quick run
```

### Paper trading

```bash
pip install -e ".[live]"
cp .env.example .env          # add your Alpaca PAPER keys
python -m trading_agent.live
```

> ⚠️ For research and education only. This is not financial advice, and the live loop is meant for **paper** accounts.

## What I learned

- **Algorithm choice.** I compared PPO with DQN on a two-ticker prototype. PPO trained faster and fits a multi-asset action space better, which matches published comparisons of DQN, PPO and A2C.
- **Data structure matters.** My first version kept each ticker's indicators in a nested multi-index, so the agent learned each stock on its own. Its training metrics were poor (explained variance ≈ 0, value loss ≈ 6.8e5). Flattening everything into one wide table with ticker-prefixed columns let the agent see patterns across stocks and sectors, and training became stable.
- **Reward shaping.** With a raw profit reward on just Apple and Microsoft, the agent learned to buy and hold. I tried a hold penalty first, then widened the data to 34 stocks over a shorter period. The final reward is a normalised step return plus a drawdown penalty.
- **Debugging the evaluation loop.** One early test showed an impossible Sharpe ratio of 23.6, caused by the final net worth resetting when the episode ended. Recording net worth before the episode ends fixed it.
- **Sim-to-live gap.** The agent trains on daily bars but trades on delayed minute bars, and live data can be missing for some tickers. The live loop zero-fills those slots so the observation stays aligned with what the model learned.

## Possible next steps

- Continuous action space for position sizing and budget allocation, in place of all-in/all-out trades
- Real-time (non-delayed) market data for live trading
- Social-media sentiment as an extra input
- Transaction costs, slippage and walk-forward validation across several market regimes

## License

MIT, © Varad Bhogayata
