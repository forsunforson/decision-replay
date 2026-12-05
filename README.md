# decision-replay

A counterfactual portfolio & investment-discipline replay engine for concentrated long-term investors.

> **Privacy notice:** This public repository contains **engine code, unit tests, and synthetic examples only**. No personal transaction logs, real holdings, or private reports are stored here.

## What It Does

Instead of backtesting alpha-seeking trading signals, `decision-replay` replays a real (or synthetic) transaction ledger under alternative **risk-management & behavioral rules** (`DecisionFork` + `RulePolicy`) to measure how discipline affects survival, drawdown pain, and compounding:

- **Three-Pool Ledger Architecture**:
  - `LIVING_POOL`: Living-expense safety buffer (alert if breached).
  - `BASKET_T2`: Defensive reservoir with inviolable floor (`basket_floor_cny`), optional ratchet inflows on `MAIN_T1` sells (`basket_ratchet_inflow_ratio`, `basket_ratchet_cap_nav_pct`, `basket_ratchet_cap_cny`), optional money-market cash yield (`basket_cash_annual_yield`), and optional dividend/defensive ETF total-return proxy (`basket_proxy_symbol`, `basket_proxy_weight`).
  - `MAIN_T1`: Core equity sleeve with unadjusted raw prices + explicit corporate actions (`STOCK_SPLIT`, `IN_SPECIE_DISTRIBUTION`, `CASH_DIVIDEND`), multi-currency FX (`CNY` / `HKD` / `USD`), and cashflow/debt events (`DEPOSIT`, `WITHDRAW`, `DEBT_BORROW`, `DEBT_REPAY`).
- **Rule Interceptors (`decision_replay/rules.py`)**:
  - Proportional or capped ratchet routing (`BEL008_RATCHET_INFLOW`).
  - Inviolable reservoir floor protection on buys (`BEL008_BASKET_FLOOR_PROTECTED`), plus optional deep-bear excess-only reflow (`BEL008_DEEP_BEAR_REFLOW`).
  - High-valuation horizontal swap cooldown (`BEL011_SWAP_BLOCKED`).
  - Targeted event skips / overrides (`skip_event_ids`, `skip_predicates`, `overrides`, `exclude_t_trade_sandbox`).
  - Strictly **alert-only** daily drawdown monitors (`MAIN_DD_40_FORCE_REVIEW`, `BASKET_DD_15_FORCE_REVIEW`, `LIVING_POOL_BREACH`, `BEL001_SINGLE_STOCK_OVER_85`) — never auto-sells.
- **Decision-Quality Metrics (`decision_replay/metrics.py`)**:
  - Time-Weighted Return (TWR) & CAGR
  - Money-Weighted Return (**XIRR**)
  - Max Drawdown, Max Underwater Days, **Ulcer Index**, **Martin Ratio**
  - Dry Powder Ratio during `main_drawdown <= -30%`
  - **C-Ledger (Sell Opportunity Cost)**: +1Y counterfactual value of every sell grouped by sell-reason category
- **Interactive Comparison Report (`decision_replay/report.py`)**:
  - Multi-branch Plotly HTML dashboard comparing NAV/TWR curves, underwater drawdowns, dry powder, and C-Ledger attribution.

## Repository Layout

```text
decision_replay/
  schema.py   # Frozen Decimal data contracts (TransactionEvent, RulePolicy, DecisionFork, ReplaySnapshot, BranchResult)
  rules.py    # Pure rule evaluators (skip, buy interception, sell routing, daily alerts)
  engine.py   # Multi-currency, corporate-action-aware counterfactual ledger replay engine
  metrics.py  # TWR, XIRR, Ulcer Index, Martin Ratio, -30% dry powder, C-Ledger
  report.py   # Interactive Plotly HTML comparison generator
tests/
  test_schema.py
  test_engine.py
  test_metrics.py
examples/
  demo_synthetic_replay.py  # Self-contained synthetic counterfactual demo
```

## Quick Start

```bash
python3 -m venv .venv
.venv/bin/pip install -e .

# Run all 36 unit tests
.venv/bin/python -m unittest discover -s tests -v

# Run self-contained synthetic counterfactual example
.venv/bin/python examples/demo_synthetic_replay.py
```
