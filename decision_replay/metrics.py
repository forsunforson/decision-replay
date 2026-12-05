"""Pain, resilience, and C-ledger performance metrics engine (M4) for decision-replay.

Pure Python standard-library implementation (no pandas / quantstats dependency).
Strictly reuses frozen dataclasses from decision_replay.schema (v1.0.0).
"""

from __future__ import annotations

from bisect import bisect_right
from collections import Counter, defaultdict
from datetime import date, timedelta
from decimal import Decimal
import math
from typing import Any, Optional, Sequence

from decision_replay.schema import (
    BranchMetrics,
    BranchResult,
    CLedgerRow,
    Currency,
    FxPoint,
    PricePoint,
    ReplaySnapshot,
    RuleInterventionLog,
    TransactionEvent,
)

ZERO = Decimal("0")
ONE = Decimal("1")
HUNDRED = Decimal("100")
DD30_THRESHOLD = Decimal("-0.30")
DAYS_PER_YEAR = 365.0
DEFAULT_SELL_REASON = "未分类"


def _build_symbol_date_index(
    price_lookup: dict[tuple[date, str], Decimal],
) -> dict[str, list[date]]:
    """Index available price dates per symbol in ascending order."""
    by_symbol: dict[str, list[date]] = defaultdict(list)
    for d, sym in price_lookup:
        by_symbol[sym].append(d)
    for dates in by_symbol.values():
        dates.sort()
    return by_symbol


def _build_fx_date_index(
    fx_lookup: dict[tuple[date, str], Decimal],
) -> dict[str, list[date]]:
    """Index available FX dates per pair/currency key in ascending order."""
    by_pair: dict[str, list[date]] = defaultdict(list)
    for d, key in fx_lookup:
        by_pair[key].append(d)
    for dates in by_pair.values():
        dates.sort()
    return by_pair


def _latest_on_or_before(sorted_dates: list[date], target: date) -> Optional[date]:
    """Return the latest date <= target from a sorted ascending date list."""
    if not sorted_dates:
        return None
    idx = bisect_right(sorted_dates, target) - 1
    if idx < 0:
        return None
    return sorted_dates[idx]


def _lookup_price_on_or_before(
    symbol: str,
    target_date: date,
    price_lookup: dict[tuple[date, str], Decimal],
    symbol_dates: dict[str, list[date]],
) -> Optional[tuple[date, Decimal]]:
    """Find (matched_date, close_raw) on or before target_date for symbol."""
    exact = price_lookup.get((target_date, symbol))
    if exact is not None:
        return target_date, exact
    dates = symbol_dates.get(symbol)
    if not dates:
        return None
    matched = _latest_on_or_before(dates, target_date)
    if matched is None:
        return None
    return matched, price_lookup[(matched, symbol)]


def _lookup_fx_on_or_before(
    currency: Currency,
    target_date: date,
    fx_lookup: dict[tuple[date, str], Decimal],
    fx_dates: dict[str, list[date]],
    fallback_rate: Optional[Decimal] = None,
) -> Optional[Decimal]:
    """Find FX rate to CNY on or before target_date.

    Supports both canonical pair keys (e.g. ``"HKD_CNY"``, ``"USD_CNY"``)
    and bare currency keys (e.g. ``"HKD"``, ``"USD"``). CNY always returns 1.
    """
    if currency == "CNY":
        return ONE

    candidate_keys = (f"{currency}_CNY", currency)
    for key in candidate_keys:
        exact = fx_lookup.get((target_date, key))
        if exact is not None:
            return exact
    for key in candidate_keys:
        dates = fx_dates.get(key)
        if not dates:
            continue
        matched = _latest_on_or_before(dates, target_date)
        if matched is not None:
            return fx_lookup[(matched, key)]

    return fallback_rate


def compute_c_ledger(
    executed_events: list[TransactionEvent],
    price_lookup: dict[tuple[date, str], Decimal],
    fx_lookup: dict[tuple[date, str], Decimal],
    available_dates: list[date],
    horizon_days: int = 365,
) -> list[CLedgerRow]:
    """Compute post-sell opportunity cost (C-ledger) rows for all SELL events."""
    sorted_avail = sorted(set(available_dates))
    if not sorted_avail:
        return []

    max_avail_date = sorted_avail[-1]
    symbol_dates = _build_symbol_date_index(price_lookup)
    fx_dates = _build_fx_date_index(fx_lookup)

    rows: list[CLedgerRow] = []
    for ev in executed_events:
        if ev.event_type != "SELL":
            continue
        if ev.quantity <= ZERO:
            continue
        if not ev.symbol or not ev.symbol.strip():
            continue

        symbol = ev.symbol.strip()
        sell_date = ev.trade_date
        target_date = sell_date + timedelta(days=horizon_days)

        if target_date > max_avail_date:
            eval_date = max_avail_date
            is_partial = True
        else:
            matched_avail = _latest_on_or_before(sorted_avail, target_date)
            if matched_avail is None:
                continue
            eval_date = matched_avail
            is_partial = False

        price_hit = _lookup_price_on_or_before(symbol, eval_date, price_lookup, symbol_dates)
        if price_hit is None:
            continue
        _, eval_price_raw = price_hit

        fx_eval = _lookup_fx_on_or_before(
            currency=ev.currency,
            target_date=eval_date,
            fx_lookup=fx_lookup,
            fx_dates=fx_dates,
            fallback_rate=ev.fx_to_cny,
        )
        if fx_eval is None:
            continue

        sell_price_raw = ev.price
        net_effect_cny = (sell_price_raw - eval_price_raw) * ev.quantity * fx_eval
        if sell_price_raw != ZERO:
            price_change_pct = (eval_price_raw - sell_price_raw) / sell_price_raw
        else:
            price_change_pct = ZERO

        sell_reason_cat = (ev.sell_reason_cat or "").strip() or DEFAULT_SELL_REASON
        actual_horizon_days = max(0, (eval_date - sell_date).days)

        rows.append(
            CLedgerRow(
                event_id=ev.event_id,
                sell_date=sell_date,
                eval_date=eval_date,
                symbol=symbol,
                quantity=ev.quantity,
                sell_price_raw=sell_price_raw,
                eval_price_raw=eval_price_raw,
                currency=ev.currency,
                sell_reason_cat=sell_reason_cat,
                net_effect_cny=net_effect_cny,
                price_change_pct=price_change_pct,
                horizon_days=actual_horizon_days,
                is_partial_horizon=is_partial,
            )
        )

    rows.sort(key=lambda r: (r.sell_date, r.event_id))
    return rows


def _compute_ulcer_index(snapshots: Sequence[ReplaySnapshot]) -> Decimal:
    """Compute Peter Martin (1987) Ulcer Index: sqrt(mean((dd_pct * 100) ** 2))."""
    if not snapshots:
        return ZERO
    sq_sum = ZERO
    for snap in snapshots:
        dd_pct = snap.twr_drawdown_pct if snap.twr_drawdown_pct < ZERO else ZERO
        dd_points = dd_pct * HUNDRED
        sq_sum += dd_points * dd_points
    mean_sq = sq_sum / Decimal(len(snapshots))
    return mean_sq.sqrt() if mean_sq > ZERO else ZERO


def _compute_max_underwater_days(snapshots: Sequence[ReplaySnapshot]) -> int:
    """Compute the longest consecutive calendar-day streak with twr_drawdown_pct < 0."""
    max_days = 0
    streak_start: Optional[date] = None
    streak_end: Optional[date] = None

    for snap in snapshots:
        if snap.twr_drawdown_pct < ZERO:
            if streak_start is None:
                streak_start = snap.snap_date
            streak_end = snap.snap_date
            days = (streak_end - streak_start).days + 1
            if days > max_days:
                max_days = days
        else:
            streak_start = None
            streak_end = None

    return max_days


def compute_branch_metrics(
    result: BranchResult,
    price_lookup: dict[tuple[date, str], Decimal],
    fx_lookup: dict[tuple[date, str], Decimal],
    available_dates: list[date],
    living_pool_floor_cny: Decimal = Decimal("1200000"),
    basket_floor_cny: Decimal = Decimal("2000000"),
    c_ledger_horizon_days: int = 365,
) -> BranchMetrics:
    """Compute concentrated value-investing pain, resilience, and C-ledger metrics."""
    if not result.snapshots:
        raise ValueError(f"Branch '{result.branch_id}' has no snapshots to evaluate.")

    snapshots = sorted(result.snapshots, key=lambda s: s.snap_date)
    first_snap = snapshots[0]
    last_snap = snapshots[-1]

    start_date = first_snap.snap_date
    end_date = last_snap.snap_date
    initial_nav_cny = first_snap.nav_cny
    final_nav_cny = last_snap.nav_cny
    net_profit_cny = final_nav_cny - initial_nav_cny - result.cumulative_net_deposits_cny

    if first_snap.twr_index > ZERO:
        total_twr_return = (last_snap.twr_index / first_snap.twr_index) - ONE
    else:
        total_twr_return = ZERO

    span_days = (end_date - start_date).days
    if span_days <= 0:
        cagr_twr = ZERO
    else:
        growth_factor = ONE + total_twr_return
        if growth_factor <= ZERO:
            cagr_twr = Decimal("-1")
        else:
            cagr_float = math.pow(float(growth_factor), DAYS_PER_YEAR / span_days) - 1.0
            cagr_twr = Decimal(str(cagr_float))

    max_drawdown_twr = min(s.twr_drawdown_pct for s in snapshots)
    ulcer_index = _compute_ulcer_index(snapshots)
    if ulcer_index == ZERO:
        martin_ratio = ZERO
    else:
        martin_ratio = (cagr_twr * HUNDRED) / ulcer_index

    max_underwater_days = _compute_max_underwater_days(snapshots)

    dd30_dry_powder = [
        s.dry_powder_ratio
        for s in snapshots
        if s.main_drawdown_pct <= DD30_THRESHOLD
    ]
    if dd30_dry_powder:
        avg_dry_powder_during_dd30: Optional[Decimal] = (
            sum(dd30_dry_powder, ZERO) / Decimal(len(dd30_dry_powder))
        )
        min_dry_powder_during_dd30: Optional[Decimal] = min(dd30_dry_powder)
    else:
        avg_dry_powder_during_dd30 = None
        min_dry_powder_during_dd30 = None

    living_pool_breach_days = sum(
        1 for s in snapshots if s.living_pool_cny < living_pool_floor_cny
    )
    basket_floor_breach_days = sum(
        1 for s in snapshots if s.basket_cny < basket_floor_cny
    )

    alert_counter: Counter[str] = Counter()
    for snap in snapshots:
        for alert_code in snap.alerts_triggered:
            alert_counter[alert_code] += 1
    alert_counts = dict(sorted(alert_counter.items()))

    intervention_count = len(result.interventions)

    c_ledger_rows = tuple(
        compute_c_ledger(
            executed_events=result.executed_events,
            price_lookup=price_lookup,
            fx_lookup=fx_lookup,
            available_dates=available_dates,
            horizon_days=c_ledger_horizon_days,
        )
    )
    c_ledger_net_effect_cny = sum((r.net_effect_cny for r in c_ledger_rows), ZERO)

    return BranchMetrics(
        branch_id=result.branch_id,
        name=result.name,
        start_date=start_date,
        end_date=end_date,
        final_nav_cny=final_nav_cny,
        net_profit_cny=net_profit_cny,
        total_twr_return=total_twr_return,
        cagr_twr=cagr_twr,
        max_drawdown_twr=max_drawdown_twr,
        ulcer_index=ulcer_index,
        martin_ratio=martin_ratio,
        max_underwater_days=max_underwater_days,
        avg_dry_powder_during_dd30=avg_dry_powder_during_dd30,
        min_dry_powder_during_dd30=min_dry_powder_during_dd30,
        living_pool_breach_days=living_pool_breach_days,
        basket_floor_breach_days=basket_floor_breach_days,
        alert_counts=alert_counts,
        intervention_count=intervention_count,
        c_ledger_net_effect_cny=c_ledger_net_effect_cny,
        c_ledger_rows=c_ledger_rows,
    )


def summarize_c_ledger_by_category(
    rows: Sequence[CLedgerRow],
) -> list[dict[str, Any]]:
    """Group C-ledger rows by sell_reason_cat and compute category subtotals."""
    grouped: dict[str, list[CLedgerRow]] = defaultdict(list)
    for row in rows:
        cat = (row.sell_reason_cat or "").strip() or DEFAULT_SELL_REASON
        grouped[cat].append(row)

    summary: list[dict[str, Any]] = []
    for cat, items in grouped.items():
        total_net = sum((r.net_effect_cny for r in items), ZERO)
        saved_count = sum(1 for r in items if r.net_effect_cny > ZERO)
        missed_count = sum(1 for r in items if r.net_effect_cny < ZERO)
        partial_count = sum(1 for r in items if r.is_partial_horizon)
        win_rate = Decimal(saved_count) / Decimal(len(items)) if items else ZERO
        summary.append(
            {
                "sell_reason_cat": cat,
                "trade_count": len(items),
                "saved_count": saved_count,
                "missed_count": missed_count,
                "partial_count": partial_count,
                "win_rate": win_rate,
                "net_effect_cny": total_net,
            }
        )

    summary.sort(key=lambda item: (-abs(item["net_effect_cny"]), item["sell_reason_cat"]))
    return summary


def build_comparison_summary(
    metrics_list: list[BranchMetrics],
    baseline_id: str = "main",
) -> list[dict[str, Any]]:
    """Build a branch-by-branch comparison table with deltas relative to baseline_id."""
    if not metrics_list:
        return []

    by_id = {m.branch_id: m for m in metrics_list}
    baseline = by_id.get(baseline_id, metrics_list[0])

    ordered = [baseline] + [m for m in metrics_list if m.branch_id != baseline.branch_id]

    rows: list[dict[str, Any]] = []
    for m in ordered:
        ulcer_reduction = baseline.ulcer_index - m.ulcer_index
        ulcer_reduction_pct = (
            ulcer_reduction / baseline.ulcer_index
            if baseline.ulcer_index > ZERO
            else None
        )
        if (
            m.avg_dry_powder_during_dd30 is not None
            and baseline.avg_dry_powder_during_dd30 is not None
        ):
            delta_avg_dp: Optional[Decimal] = (
                m.avg_dry_powder_during_dd30 - baseline.avg_dry_powder_during_dd30
            )
        else:
            delta_avg_dp = None

        if (
            m.min_dry_powder_during_dd30 is not None
            and baseline.min_dry_powder_during_dd30 is not None
        ):
            delta_min_dp: Optional[Decimal] = (
                m.min_dry_powder_during_dd30 - baseline.min_dry_powder_during_dd30
            )
        else:
            delta_min_dp = None

        rows.append(
            {
                "branch_id": m.branch_id,
                "name": m.name,
                "is_baseline": m.branch_id == baseline.branch_id,
                "start_date": m.start_date,
                "end_date": m.end_date,
                "final_nav_cny": m.final_nav_cny,
                "delta_nav_cny": m.final_nav_cny - baseline.final_nav_cny,
                "net_profit_cny": m.net_profit_cny,
                "delta_net_profit_cny": m.net_profit_cny - baseline.net_profit_cny,
                "total_twr_return": m.total_twr_return,
                "delta_twr_return": m.total_twr_return - baseline.total_twr_return,
                "cagr_twr": m.cagr_twr,
                "delta_cagr_twr": m.cagr_twr - baseline.cagr_twr,
                "max_drawdown_twr": m.max_drawdown_twr,
                "max_drawdown_improvement": m.max_drawdown_twr - baseline.max_drawdown_twr,
                "ulcer_index": m.ulcer_index,
                "ulcer_index_reduction": ulcer_reduction,
                "ulcer_index_reduction_pct": ulcer_reduction_pct,
                "martin_ratio": m.martin_ratio,
                "delta_martin_ratio": m.martin_ratio - baseline.martin_ratio,
                "max_underwater_days": m.max_underwater_days,
                "delta_underwater_days": m.max_underwater_days - baseline.max_underwater_days,
                "avg_dry_powder_during_dd30": m.avg_dry_powder_during_dd30,
                "min_dry_powder_during_dd30": m.min_dry_powder_during_dd30,
                "delta_avg_dry_powder_dd30": delta_avg_dp,
                "delta_min_dry_powder_dd30": delta_min_dp,
                "living_pool_breach_days": m.living_pool_breach_days,
                "basket_floor_breach_days": m.basket_floor_breach_days,
                "intervention_count": m.intervention_count,
                "c_ledger_net_effect_cny": m.c_ledger_net_effect_cny,
                "delta_c_ledger_net_effect_cny": (
                    m.c_ledger_net_effect_cny - baseline.c_ledger_net_effect_cny
                ),
            }
        )

    return rows


def compute_xirr(
    cashflows: Sequence[tuple[date, Decimal]],
) -> Optional[Decimal]:
    """Compute annualized money-weighted return (XIRR, Excel convention).

    Sign convention (investor perspective):
      - Cash put INTO the portfolio (opening NAV, DEPOSIT) is negative (< 0).
      - Cash taken OUT of the portfolio (WITHDRAW, ending NAV) is positive (> 0).
    Returns None if cashflows do not contain both negative and positive values
    or if no root exists in (-0.99, 100.0).
    """
    cleaned = [(d, v) for d, v in cashflows if v != ZERO]
    if len(cleaned) < 2:
        return None
    has_neg = any(v < ZERO for _, v in cleaned)
    has_pos = any(v > ZERO for _, v in cleaned)
    if not (has_neg and has_pos):
        return None

    d0 = min(d for d, _ in cleaned)
    terms = [((d - d0).days / DAYS_PER_YEAR, float(v)) for d, v in cleaned]
    if all(t == 0.0 for t, _ in terms):
        return None

    def npv(rate: float) -> float:
        base = 1.0 + rate
        return sum(v / math.pow(base, t) for t, v in terms)

    # Bracket root dynamically across (-0.99, 100.0)
    grid = [-0.99, -0.9, -0.7, -0.5, -0.2, 0.0, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 50.0, 100.0]
    lo: Optional[float] = None
    hi: Optional[float] = None
    f_lo = 0.0
    prev_r = grid[0]
    prev_f = npv(prev_r)
    if abs(prev_f) < 1e-8:
        return Decimal(str(round(prev_r, 8)))
    for r in grid[1:]:
        fr = npv(r)
        if abs(fr) < 1e-8:
            return Decimal(str(round(r, 8)))
        if prev_f * fr < 0.0:
            lo, hi, f_lo = prev_r, r, prev_f
            break
        prev_r, prev_f = r, fr

    if lo is None or hi is None:
        return None

    for _ in range(120):
        mid = (lo + hi) / 2.0
        f_mid = npv(mid)
        if abs(f_mid) < 1e-8 or (hi - lo) < 1e-10:
            return Decimal(str(round(mid, 8)))
        if f_lo * f_mid <= 0.0:
            hi = mid
        else:
            lo, f_lo = mid, f_mid
    return Decimal(str(round((lo + hi) / 2.0, 8)))


def compute_branch_xirr(result: BranchResult) -> Optional[Decimal]:
    """Compute XIRR directly from a BranchResult's snapshots (opening NAV + external flows + ending NAV)."""
    if not result.snapshots:
        return None
    snaps = sorted(result.snapshots, key=lambda s: s.snap_date)
    first_snap = snaps[0]
    last_snap = snaps[-1]
    cfs: list[tuple[date, Decimal]] = []
    # Opening value excluding day-0 external flow (which is included separately below)
    opening_pre_flow = first_snap.nav_cny - first_snap.net_external_flow_cny
    if opening_pre_flow > ZERO:
        cfs.append((first_snap.snap_date, -opening_pre_flow))
    for s in snaps:
        if s.net_external_flow_cny != ZERO:
            cfs.append((s.snap_date, -s.net_external_flow_cny))
    cfs.append((last_snap.snap_date, last_snap.nav_cny))
    return compute_xirr(cfs)


__all__ = [
    "BranchMetrics",
    "BranchResult",
    "CLedgerRow",
    "FxPoint",
    "PricePoint",
    "ReplaySnapshot",
    "RuleInterventionLog",
    "TransactionEvent",
    "build_comparison_summary",
    "compute_branch_metrics",
    "compute_branch_xirr",
    "compute_c_ledger",
    "compute_xirr",
    "summarize_c_ledger_by_category",
]
