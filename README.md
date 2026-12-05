# decision-replay

A counterfactual portfolio & investment-discipline replay engine for concentrated long-term investors.

> **Privacy notice:** This public repository contains **engine code, unit tests, and synthetic examples only**. No personal transaction logs, real holdings, or private reports are stored here.

## What It Does

Instead of backtesting alpha-seeking trading signals, `decision-replay` replays a real (or synthetic) transaction ledger under alternative **risk-management & behavioral rules** (`DecisionFork` + `RulePolicy`) to measure how discipline affects survival, drawdown pain, and compounding:

- **Three-Pool Ledger Architecture**:
  - `LIVING_POOL`: Living-expense safety buffer (alert if breached).
  - `BASKET_T2`: Defensive reservoir with inviolable floor (`basket_floor_cny`), optional ratchet inflows on `MAIN_T1` sells (`basket_ratchet_inflow_ratio`, `basket_ratchet_cap_nav_pct`, `basket_ratchet_cap_cny`), optional money-market cash yield (`basket_cash_annual_yield`), optional dividend/defensive ETF total-return proxy (`basket_proxy_symbol`, `basket_proxy_weight`, `basket_proxy_annual_drag`), proportional withdrawal, and drift-band EOD rebalancing (`basket_rebalance_band`).
  - `MAIN_T1`: Core equity sleeve with unadjusted raw prices + explicit corporate actions (`STOCK_SPLIT` including native `bonus_shares`, `IN_SPECIE_DISTRIBUTION`, `CASH_DIVIDEND`), multi-currency FX (`CNY` / `HKD` / `USD`), realistic trading/FX friction (`default_hk_fee_bps`, `default_cn_fee_bps`, `default_us_fee_bps`, `fx_spread_bps`, `basket_proxy_fee_bps`), and debt/overdraft daily interest (`debt_annual_interest_rate`).
- **Rule Interceptors (`decision_replay/rules.py`)**:
  - Causal intraday valuation using prior trading day (`prev_dt`) + observed fill price to eliminate intraday look-ahead bias.
  - Proportional or capped ratchet routing (`BEL008_RATCHET_INFLOW`).
  - Inviolable reservoir floor protection on buys (`BEL008_BASKET_FLOOR_PROTECTED`), plus optional deep-bear excess-only reflow (`BEL008_DEEP_BEAR_REFLOW`) and `buy_scaling_mode="proportional"` counterfactual order scaling.
  - High-valuation horizontal swap cooldown (`BEL011_SWAP_BLOCKED`).
  - Targeted event skips / overrides (`skip_event_ids`, `skip_predicates`, `overrides`, `exclude_t_trade_sandbox`).
  - Unified missing-deposit inference (`infer_missing_deposits`) for strictly apples-to-apples multi-branch replays.
  - Strictly **alert-only** daily drawdown monitors (`MAIN_DD_40_FORCE_REVIEW`, `BASKET_DD_15_FORCE_REVIEW`, `LIVING_POOL_BREACH`, `BEL001_SINGLE_STOCK_OVER_85`) — never auto-sells.
- **Decision-Quality Metrics (`decision_replay/metrics.py`)**:
  - Time-Weighted Return (TWR) & CAGR
  - Money-Weighted Return (**XIRR**) with fine-grid multi-root diagnostics (`compute_xirr_with_diagnostics`)
  - Max Drawdown, Max Underwater Days, **Ulcer Index**, **Martin Ratio** (risk-free rate adjusted, default `rf = 2%`)
  - Dry Powder Ratio during `main_drawdown <= -30%`
  - **C-Ledger (Sell Opportunity Cost)**: dual-date FX + dividend/split-adjusted (`adj_factor` or `corporate_actions`) counterfactual sell audit with per-CNY average hedge rate and FIFO net-sell deduplication (`summarize_c_ledger_overall`).
- **Interactive Comparison Report (`decision_replay/report.py`)**:
  - Multi-branch Plotly HTML dashboard comparing NAV/TWR curves, policy-driven floor overlays, underwater drawdowns, dry powder, and C-Ledger attribution.

## What's New in v1.1

- Eliminated intraday look-ahead bias (`prev_dt` valuation) and ex-dividend main-sleeve drawdown pollution.
- Added proportional basket redemption + optional EOD drift-band rebalancing (`basket_rebalance_band`).
- Added configurable default trading fees (`bps`), cross-currency FX spread (`fx_spread_bps`), ETF annual tax/tracking drag (`basket_proxy_annual_drag`), overdraft-to-liability accounting, and daily debt interest (`debt_annual_interest_rate`).
- Added native `STOCK_SPLIT` `bonus_shares` support and strict validation for malformed corporate action events.
- Upgraded C-Ledger to dual-date FX + total-return adjustment + per-CNY hedge rate + FIFO net-sell deduplication.
- Upgraded Martin Ratio to deduct risk-free rate (default `2%`), fine-grid multi-root XIRR diagnostics, and policy-driven report floor overlays.
- Added `buy_scaling_mode="proportional"` and `infer_missing_deposits()` for robust counterfactual sensitivity bounds.

## Repository Layout

```text
decision_replay/
  schema.py   # Frozen Decimal data contracts (v1.1.0)
  rules.py    # Pure rule evaluators (skip, buy interception, sell routing, daily alerts)
  engine.py   # Multi-currency, friction- and corporate-action-aware counterfactual replay engine
  metrics.py  # TWR, fine-grid XIRR, Ulcer Index, Martin Ratio (Rf-adjusted), C-Ledger + FIFO dedup
  report.py   # Interactive Plotly HTML comparison generator
tests/
  test_schema.py
  test_engine.py
  test_metrics.py
examples/
  demo_synthetic_replay.py  # Self-contained synthetic counterfactual demo (incl. v1.1 features)
```

## Quick Start

```bash
python3 -m venv .venv
.venv/bin/pip install -e .

# Run all 48 unit tests
.venv/bin/python -m unittest discover -s tests -v

# Run self-contained synthetic counterfactual example
.venv/bin/python examples/demo_synthetic_replay.py
```
