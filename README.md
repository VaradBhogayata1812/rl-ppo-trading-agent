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

Held-out test period (most recent 20% of 2019–2024), starting capital $10,000:

| Metric | PPO agent |
|---|---|
| Net profit | _add from dissertation_ |
| Sharpe ratio (annualised) | _add_ |
| Max drawdown | _add_ |

<!-- After running `python -m trading_agent.train`, copy results/equity_curve.png to docs/ and uncomment:
![Equity curve](docs/equity_curve.png)
-->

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

- **Reward shaping.** I iterated through 15+ versions of the environment. Return alone doesn't penalise risk, so the final reward adds a drawdown penalty to discourage large losses from peak.
- **Feature selection.** `ta` generates 80+ indicators. I chose 13 complementary signals per ticker covering volume, volatility, trend, momentum and returns, which keeps the observation compact (442 values for 34 stocks).
- **Sim-to-live gap.** The agent trains on daily bars but trades on minute bars, and live data can be missing for some tickers. The live loop zero-fills those slots so the observation stays aligned with what the model learned.

## Possible next steps

- Transaction costs and slippage in the environment
- Walk-forward validation across several market regimes
- Continuous position sizing (`Box` action space) in place of all-in/all-out trades
- Comparison against DQN and A2C baselines

## License

MIT, © Varad Bhogayata
