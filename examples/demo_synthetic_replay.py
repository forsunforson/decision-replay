#!/usr/bin/env python3
"""Self-contained synthetic counterfactual demo (zero private data).

Demonstrates:
  - 3-pool isolation (LIVING_POOL / BASKET_T2 / MAIN_T1)
  - Comparing 0% cash vs 50% MMF + 50% Dividend ETF proxy in BASKET_T2
  - Proportional ratchet skim (30%) vs NAV-capped ratchet (30% NAV) vs 100% sell-lock
  - TWR, XIRR, MaxDD, Ulcer Index, Martin Ratio, and -15% basket drawdown alert
"""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from decision_replay.engine import MarketData, infer_missing_deposits, run_forks
from decision_replay.metrics import (
    build_comparison_summary,
    compute_branch_metrics,
    compute_branch_xirr,
    summarize_c_ledger_overall,
)
from decision_replay.schema import (
    DecisionFork,
    FxPoint,
    HoldingPosition,
    OpeningState,
    PricePoint,
    RulePolicy,
    TransactionEvent,
)


def build_synthetic_market() -> tuple[MarketData, list[PricePoint], list[FxPoint]]:
    start = date(2024, 1, 1)
    prices: list[PricePoint] = []
    fx_points: list[FxPoint] = []
    for i in range(500):
        dt = start + timedelta(days=i)
        if dt.weekday() >= 5:
            continue
        # Growth stock A: strong rally (+80%) then deep correction (-45%)
        if i < 250:
            px_a = Decimal(str(round(100 * (1 + 0.8 * i / 250) + 4 * math.sin(i / 12), 4)))
        else:
            px_a = Decimal(str(round(180 * (1 - 0.45 * (i - 250) / 250) + 3 * math.cos(i / 10), 4)))
        # Growth stock B: choppy drawdown (-35%)
        px_b = Decimal(str(round(50 * (1 - 0.35 * i / 500) + 3 * math.sin(i / 15), 4)))
        # Dividend ETF proxy: mild steady gain (+18%) with a temporary -16% dip around day 200
        dip = -0.16 * math.exp(-((i - 200) / 25) ** 2)
        px_div = Decimal(str(round(10 * (1 + 0.18 * i / 500 + dip), 4)))
        prices.extend([
            PricePoint(dt, "GROWTH_A.HK", px_a, "HKD"),
            PricePoint(dt, "GROWTH_B.HK", px_b, "HKD"),
            PricePoint(dt, "DIV_ETF.SS", px_div, "CNY"),
        ])
        fx_points.append(FxPoint(dt, "HKD_CNY", Decimal("0.92")))
    return MarketData(prices, fx_points), prices, fx_points


def main() -> None:
    market, prices, fx_points = build_synthetic_market()
    opening = OpeningState(
        as_of=date(2024, 1, 1),
        cash={"CNY": Decimal("500000"), "HKD": Decimal("0"), "USD": Decimal("0")},
        holdings={
            "GROWTH_A.HK": HoldingPosition("GROWTH_A.HK", Decimal("80000"), Decimal("100"), "HKD", "MAIN_T1"),
        },
        living_pool_cny=Decimal("1200000"),
        basket_cash_cny=Decimal("2000000"),
        sleeve_mode=True,
    )
    events = [
        # Trim GROWTH_A on rally and rotate into GROWTH_B
        TransactionEvent("s1", date(2024, 5, 15), "SELL", "GROWTH_A.HK", quantity=Decimal("30000"), price=Decimal("140"), currency="HKD"),
        TransactionEvent("b1", date(2024, 5, 20), "BUY", "GROWTH_B.HK", quantity=Decimal("70000"), price=Decimal("46"), currency="HKD"),
        TransactionEvent("s2", date(2024, 9, 2), "SELL", "GROWTH_A.HK", quantity=Decimal("30000"), price=Decimal("175"), currency="HKD"),
        TransactionEvent("b2", date(2024, 9, 10), "BUY", "GROWTH_B.HK", quantity=Decimal("100000"), price=Decimal("42"), currency="HKD"),
    ]
    base_proxy = dict(
        living_pool_floor_cny=Decimal("1200000"),
        basket_floor_cny=Decimal("2000000"),
        basket_proxy_symbol="DIV_ETF.SS",
        basket_proxy_currency="CNY",
        basket_proxy_weight=Decimal("0.5"),
        basket_cash_annual_yield=Decimal("0.02"),
        basket_rebalance_band=Decimal("0.10"),
        basket_proxy_fee_bps=Decimal("5"),
        basket_proxy_annual_drag=Decimal("0.002"),
        default_hk_fee_bps=Decimal("15"),
        fx_spread_bps=Decimal("25"),
        basket_dd_review_alert=Decimal("-0.15"),
        deep_bear_reflow_dd=Decimal("-0.99"),
        allow_negative_cash_auto_deposit=False,
    )
    inferred = infer_missing_deposits(events, [], opening, market)
    unified_events = events + inferred
    forks = [
        DecisionFork("main", "Baseline (No Ratchet)", "", date(2024, 1, 1), RulePolicy("main", "Baseline", allow_negative_cash_auto_deposit=False, default_hk_fee_bps=Decimal("15"), fx_spread_bps=Decimal("25"))),
        DecisionFork("skim_30", "30% Proportional Skim (Truncate)", "", date(2024, 1, 1), RulePolicy("skim_30", "30% Skim", basket_ratchet_enabled=True, enforce_basket_floor_on_buy=True, basket_ratchet_inflow_ratio=Decimal("0.30"), **base_proxy)),
        DecisionFork("skim_30_p", "30% Proportional Skim (Scaled)", "", date(2024, 1, 1), RulePolicy("skim_30_p", "30% Skim Scaled", basket_ratchet_enabled=True, enforce_basket_floor_on_buy=True, basket_ratchet_inflow_ratio=Decimal("0.30"), buy_scaling_mode="proportional", **base_proxy)),
        DecisionFork("cap_30pct", "30% NAV Cap (50% Skim Until Cap)", "", date(2024, 1, 1), RulePolicy("cap_30pct", "30% NAV Cap", basket_ratchet_enabled=True, enforce_basket_floor_on_buy=True, basket_ratchet_inflow_ratio=Decimal("0.50"), basket_ratchet_cap_nav_pct=Decimal("0.30"), **base_proxy)),
        DecisionFork("lock_100", "100% Sell-Lock (Extreme Reference)", "", date(2024, 1, 1), RulePolicy("lock_100", "100% Lock", basket_ratchet_enabled=True, enforce_basket_floor_on_buy=True, basket_ratchet_inflow_ratio=Decimal("1.0"), **base_proxy)),
    ]

    results = run_forks(unified_events, [], opening, market, forks)
    price_lookup = {(p.trade_date, p.symbol): p.close_raw for p in prices}
    fx_lookup = {(f.trade_date, f.pair): f.rate for f in fx_points}
    avail_dates = sorted({p.trade_date for p in prices})

    metrics = {k: compute_branch_metrics(v, price_lookup, fx_lookup, avail_dates) for k, v in results.items()}
    summary = build_comparison_summary(list(metrics.values()), baseline_id="main")
    for row in summary:
        bid = row["branch_id"]
        xr = compute_branch_xirr(results[bid])
        co = summarize_c_ledger_overall(metrics[bid].c_ledger_rows, executed_events=results[bid].executed_events, fx_lookup=fx_lookup)
        xr_s = "N/A" if xr is None else f"{float(xr)*100:+.1f}%"
        print(
            f"[{bid:9s}] Final NAV: {float(row['final_nav_cny'])/1e4:7.1f}w | "
            f"TWR: {float(row['total_twr_return'])*100:+5.1f}% | XIRR: {xr_s:>6s} | "
            f"MaxDD: {float(row['max_drawdown_twr'])*100:5.1f}% | Ulcer: {float(row['ulcer_index']):5.2f} | "
            f"Martin: {float(row['martin_ratio']):5.2f} | C-Dedup: {float(co['dedup_net_effect_cny'])/1e4:+6.1f}w"
        )


if __name__ == "__main__":
    main()
