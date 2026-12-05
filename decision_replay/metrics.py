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
import warnings

from decision_replay.schema import (
    BranchMetrics,
    BranchResult,
    CLedgerRow,
    Currency,
    FxPoint,
    PricePoint,
    ReplaySnapshot,
    RuleInterventionLog,
    RulePolicy,
    TransactionEvent,
    to_decimal,
)

ZERO = Decimal("0")
ONE = Decimal("1")
HUNDRED = Decimal("100")
DD30_THRESHOLD = Decimal("-0.30")
DEFAULT_RISK_FREE_RATE = Decimal("0.02")
DEFAULT_LIVING_POOL_FLOOR_CNY = Decimal("1200000")
DEFAULT_BASKET_FLOOR_CNY = Decimal("2000000")
DAYS_PER_YEAR = 365.0
DEFAULT_SELL_REASON = "未分类"


def _parse_ratio_dec(value: Any, default: str = "1") -> Decimal:
    if value is None or value == "":
        return Decimal(default)
    if isinstance(value, Decimal):
        return value
    s = str(value).strip()
    if "/" in s:
        num_s, den_s = s.split("/", 1)
        den = Decimal(den_s.strip())
        if den == ZERO:
            return Decimal(default)
        return Decimal(num_s.strip()) / den
    return Decimal(s)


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
    adj_factor_lookup: Optional[dict[tuple[date, str], Decimal]] = None,
    corporate_actions: Optional[Sequence[TransactionEvent]] = None,
) -> list[CLedgerRow]:
    """Compute post-sell opportunity cost (C-ledger) rows for all SELL events.

    Uses dual-date FX (``sell_px * fx_sell - eval_px_adj * fx_eval``) and supports
    total-return dividend/split adjustment via ``adj_factor_lookup`` (preferred) or
    explicit ``corporate_actions``.
    """
    sorted_avail = sorted(set(available_dates))
    if not sorted_avail:
        return []

    max_avail_date = sorted_avail[-1]
    symbol_dates = _build_symbol_date_index(price_lookup)
    fx_dates = _build_fx_date_index(fx_lookup)
    adj_dates = _build_symbol_date_index(adj_factor_lookup) if adj_factor_lookup else {}

    ca_by_symbol: dict[str, list[TransactionEvent]] = defaultdict(list)
    if corporate_actions:
        for ca in corporate_actions:
            if ca.symbol:
                ca_by_symbol[ca.symbol.strip()].append(ca)
        for items in ca_by_symbol.values():
            items.sort(key=lambda e: (e.trade_date, e.event_id))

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

        fx_sell = (
            ev.fx_to_cny
            if ev.fx_to_cny is not None
            else _lookup_fx_on_or_before(
                currency=ev.currency,
                target_date=sell_date,
                fx_lookup=fx_lookup,
                fx_dates=fx_dates,
                fallback_rate=fx_eval,
            )
        )
        if fx_sell is None:
            fx_sell = fx_eval

        # Compute dividend/split-adjusted evaluation price (total-return equivalent)
        eval_price_adj = eval_price_raw
        used_adj_factor = False
        if adj_factor_lookup:
            adj_sell_hit = _lookup_price_on_or_before(symbol, sell_date, adj_factor_lookup, adj_dates)
            adj_eval_hit = _lookup_price_on_or_before(symbol, eval_date, adj_factor_lookup, adj_dates)
            if (
                adj_sell_hit is not None
                and adj_eval_hit is not None
                and adj_sell_hit[1] > ZERO
                and adj_eval_hit[1] > ZERO
            ):
                eval_price_adj = eval_price_raw * (adj_eval_hit[1] / adj_sell_hit[1])
                used_adj_factor = True

        if not used_adj_factor and symbol in ca_by_symbol:
            split_mult = ONE
            div_ps = ZERO
            for ca in ca_by_symbol[symbol]:
                if not (sell_date < ca.trade_date <= eval_date):
                    continue
                if ca.event_type == "STOCK_SPLIT":
                    raw_r = ca.extra.get("split_ratio")
                    if raw_r is not None and str(raw_r).strip() != "":
                        r_dec = _parse_ratio_dec(raw_r, default="1")
                        if r_dec > ZERO:
                            split_mult *= r_dec
                elif ca.event_type == "CASH_DIVIDEND":
                    if ca.price > ZERO:
                        tax_rate = to_decimal(ca.extra.get("tax_rate", "0"))
                        div_ps += ca.price * (ONE - tax_rate) * split_mult
                elif ca.event_type == "IN_SPECIE_DISTRIBUTION":
                    d_sym = ca.extra.get("dist_symbol")
                    d_ratio_raw = ca.extra.get("dist_ratio")
                    if d_sym and d_ratio_raw is not None:
                        d_ratio = _parse_ratio_dec(d_ratio_raw, default="0")
                        d_hit = _lookup_price_on_or_before(str(d_sym), eval_date, price_lookup, symbol_dates)
                        d_px = (
                            d_hit[1]
                            if d_hit is not None
                            else to_decimal(ca.extra.get("dist_ex_open_price", "0"))
                        )
                        if d_px > ZERO and d_ratio > ZERO:
                            div_ps += d_px * d_ratio * split_mult
            eval_price_adj = eval_price_raw * split_mult + div_ps

        sell_price_raw = ev.price
        sell_value_cny = sell_price_raw * ev.quantity * fx_sell
        eval_value_cny = eval_price_adj * ev.quantity * fx_eval
        net_effect_cny = sell_value_cny - eval_value_cny

        if sell_price_raw != ZERO:
            price_change_pct = (eval_price_adj - sell_price_raw) / sell_price_raw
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
                eval_price_adj=eval_price_adj,
                sell_fx=fx_sell,
                eval_fx=fx_eval,
                sell_value_cny=sell_value_cny,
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
    living_pool_floor_cny: Optional[Decimal] = None,
    basket_floor_cny: Optional[Decimal] = None,
    c_ledger_horizon_days: int = 365,
    *,
    policy: Optional[RulePolicy] = None,
    risk_free_rate: Decimal = DEFAULT_RISK_FREE_RATE,
    adj_factor_lookup: Optional[dict[tuple[date, str], Decimal]] = None,
    corporate_actions: Optional[Sequence[TransactionEvent]] = None,
) -> BranchMetrics:
    """Compute concentrated value-investing pain, resilience, and C-ledger metrics."""
    if not result.snapshots:
        raise ValueError(f"Branch '{result.branch_id}' has no snapshots to evaluate.")

    eff_living_floor = (
        living_pool_floor_cny
        if living_pool_floor_cny is not None
        else (policy.living_pool_floor_cny if policy is not None else DEFAULT_LIVING_POOL_FLOOR_CNY)
    )
    eff_basket_floor = (
        basket_floor_cny
        if basket_floor_cny is not None
        else (policy.basket_floor_cny if policy is not None else DEFAULT_BASKET_FLOOR_CNY)
    )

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
        martin_ratio = ((cagr_twr - risk_free_rate) * HUNDRED) / ulcer_index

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
        1 for s in snapshots if s.living_pool_cny < eff_living_floor
    )
    basket_floor_breach_days = sum(
        1 for s in snapshots if s.basket_cny < eff_basket_floor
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
            adj_factor_lookup=adj_factor_lookup,
            corporate_actions=corporate_actions,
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


def _row_sell_value_cny(row: CLedgerRow) -> Decimal:
    if row.sell_value_cny is not None:
        return row.sell_value_cny
    fx = row.sell_fx if row.sell_fx is not None else ONE
    return row.sell_price_raw * row.quantity * fx


def summarize_c_ledger_by_category(
    rows: Sequence[CLedgerRow],
) -> list[dict[str, Any]]:
    """Group C-ledger rows by sell_reason_cat and compute category subtotals + avg hedge rate."""
    grouped: dict[str, list[CLedgerRow]] = defaultdict(list)
    for row in rows:
        cat = (row.sell_reason_cat or "").strip() or DEFAULT_SELL_REASON
        grouped[cat].append(row)

    summary: list[dict[str, Any]] = []
    for cat, items in grouped.items():
        total_net = sum((r.net_effect_cny for r in items), ZERO)
        total_sell = sum((_row_sell_value_cny(r) for r in items), ZERO)
        avg_hedge_rate = (total_net / total_sell) if total_sell > ZERO else ZERO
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
                "total_sell_cny": total_sell,
                "avg_hedge_rate": avg_hedge_rate,
                "net_effect_cny": total_net,
            }
        )

    summary.sort(key=lambda item: (-abs(item["net_effect_cny"]), item["sell_reason_cat"]))
    return summary


def summarize_c_ledger_overall(
    rows: Sequence[CLedgerRow],
    executed_events: Optional[Sequence[TransactionEvent]] = None,
    fx_lookup: Optional[dict[tuple[date, str], Decimal]] = None,
) -> dict[str, Any]:
    """Aggregate C-ledger with total sell notional, per-CNY hedge rate, and FIFO net-sell deduplication.

    Deduplication matches each SELL against subsequent same-symbol BUY events inside
    ``(sell_date, eval_date]`` so high-frequency round-trip churn cannot double-count
    the same post-sell drop N times:
      - ``dedup_net_effect_cny``: C-ledger effect strictly on un-rebought net-sold shares.
      - ``reentry_adjusted_effect_cny``: un-rebought effect + actual round-trip spread
        ``(sell_px * fx_sell - buy_px * fx_buy)`` on shares bought back within the horizon.
    """
    sorted_rows = sorted(rows, key=lambda r: (r.sell_date, r.event_id))
    total_sell_cny = sum((_row_sell_value_cny(r) for r in sorted_rows), ZERO)
    gross_net_effect_cny = sum((r.net_effect_cny for r in sorted_rows), ZERO)
    avg_hedge_rate = (gross_net_effect_cny / total_sell_cny) if total_sell_cny > ZERO else ZERO
    saved_count = sum(1 for r in sorted_rows if r.net_effect_cny > ZERO)
    win_rate = Decimal(saved_count) / Decimal(len(sorted_rows)) if sorted_rows else ZERO

    fx_map = fx_lookup or {}
    fx_dates = _build_fx_date_index(fx_map) if fx_map else {}

    # Prepare mutable FIFO buy queues per symbol
    buys_by_symbol: dict[str, list[list[Any]]] = defaultdict(list)
    if executed_events:
        buy_evs = sorted(
            (e for e in executed_events if e.event_type == "BUY" and e.symbol and e.quantity > ZERO),
            key=lambda e: (e.trade_date, e.event_id),
        )
        for b in buy_evs:
            buys_by_symbol[b.symbol.strip()].append([b, b.quantity])

    dedup_sell_cny = ZERO
    dedup_net_effect_cny = ZERO
    round_trip_effect_cny = ZERO
    rebought_sell_cny = ZERO

    for r in sorted_rows:
        r_sell_val = _row_sell_value_cny(r)
        fx_sell = r.sell_fx if r.sell_fx is not None else ONE
        rem_sell = r.quantity

        if r.symbol in buys_by_symbol and rem_sell > ZERO:
            for item in buys_by_symbol[r.symbol]:
                if rem_sell <= ZERO:
                    break
                b_ev: TransactionEvent = item[0]
                b_rem: Decimal = item[1]
                if b_rem <= ZERO:
                    continue
                if b_ev.trade_date <= r.sell_date:
                    continue
                if b_ev.trade_date > r.eval_date:
                    break
                matched = min(rem_sell, b_rem)
                item[1] = b_rem - matched
                rem_sell -= matched

                fx_buy = (
                    b_ev.fx_to_cny
                    if b_ev.fx_to_cny is not None
                    else _lookup_fx_on_or_before(
                        currency=b_ev.currency,
                        target_date=b_ev.trade_date,
                        fx_lookup=fx_map,
                        fx_dates=fx_dates,
                        fallback_rate=fx_sell,
                    )
                )
                if fx_buy is None:
                    fx_buy = fx_sell

                rebought_sell_cny += matched * r.sell_price_raw * fx_sell
                round_trip_effect_cny += matched * (r.sell_price_raw * fx_sell - b_ev.price * fx_buy)

        net_sold_qty = rem_sell
        if r.quantity > ZERO and net_sold_qty > ZERO:
            frac = net_sold_qty / r.quantity
            dedup_sell_cny += r_sell_val * frac
            dedup_net_effect_cny += r.net_effect_cny * frac

    dedup_hedge_rate = (dedup_net_effect_cny / dedup_sell_cny) if dedup_sell_cny > ZERO else ZERO
    rebought_notional_ratio = (rebought_sell_cny / total_sell_cny) if total_sell_cny > ZERO else ZERO
    reentry_adjusted_effect_cny = dedup_net_effect_cny + round_trip_effect_cny
    reentry_hedge_rate = (reentry_adjusted_effect_cny / total_sell_cny) if total_sell_cny > ZERO else ZERO

    return {
        "trade_count": len(sorted_rows),
        "saved_count": saved_count,
        "win_rate": win_rate,
        "total_sell_cny": total_sell_cny,
        "gross_net_effect_cny": gross_net_effect_cny,
        "avg_hedge_rate": avg_hedge_rate,
        "dedup_sell_cny": dedup_sell_cny,
        "dedup_net_effect_cny": dedup_net_effect_cny,
        "dedup_hedge_rate": dedup_hedge_rate,
        "rebought_sell_cny": rebought_sell_cny,
        "rebought_notional_ratio": rebought_notional_ratio,
        "round_trip_effect_cny": round_trip_effect_cny,
        "reentry_adjusted_effect_cny": reentry_adjusted_effect_cny,
        "reentry_hedge_rate": reentry_hedge_rate,
    }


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


def _build_xirr_fine_grid() -> list[float]:
    grid: list[float] = []
    # [-0.99, 1.00] step 0.01 (200 points)
    for i in range(-99, 101):
        grid.append(round(i * 0.01, 4))
    # (1.00, 5.00] step 0.05 (80 points)
    for i in range(21, 101):
        grid.append(round(i * 0.05, 4))
    # (5.00, 20.00] step 0.25 (60 points)
    for i in range(21, 81):
        grid.append(round(i * 0.25, 4))
    # (20.00, 100.00] step 1.0 (80 points)
    for i in range(21, 101):
        grid.append(float(i))
    return grid


_XIRR_FINE_GRID = _build_xirr_fine_grid()


def compute_xirr_with_diagnostics(
    cashflows: Sequence[tuple[date, Decimal]],
) -> tuple[Optional[Decimal], list[Decimal], bool]:
    """Compute XIRR using fine-grid scanning and return ``(selected_root, all_roots, has_multiple_roots)``."""
    cleaned = [(d, v) for d, v in cashflows if v != ZERO]
    if len(cleaned) < 2:
        return (None, [], False)
    has_neg = any(v < ZERO for _, v in cleaned)
    has_pos = any(v > ZERO for _, v in cleaned)
    if not (has_neg and has_pos):
        return (None, [], False)

    d0 = min(d for d, _ in cleaned)
    terms = [((d - d0).days / DAYS_PER_YEAR, float(v)) for d, v in cleaned]
    if all(t == 0.0 for t, _ in terms):
        return (None, [], False)

    def npv(rate: float) -> float:
        base = 1.0 + rate
        return sum(v / math.pow(base, t) for t, v in terms)

    def bisect_root(lo: float, hi: float, f_lo: float) -> float:
        for _ in range(120):
            mid = (lo + hi) / 2.0
            f_mid = npv(mid)
            if abs(f_mid) < 1e-8 or (hi - lo) < 1e-10:
                return mid
            if f_lo * f_mid <= 0.0:
                hi = mid
            else:
                lo, f_lo = mid, f_mid
        return (lo + hi) / 2.0

    raw_roots: list[float] = []
    prev_r = _XIRR_FINE_GRID[0]
    prev_f = npv(prev_r)
    if abs(prev_f) < 1e-8:
        raw_roots.append(prev_r)
    for r in _XIRR_FINE_GRID[1:]:
        fr = npv(r)
        if abs(fr) < 1e-8:
            raw_roots.append(r)
        elif prev_f * fr < 0.0:
            raw_roots.append(bisect_root(prev_r, r, prev_f))
        prev_r, prev_f = r, fr

    if not raw_roots:
        return (None, [], False)

    # Deduplicate roots within 1e-5
    raw_roots.sort()
    dedup_roots: list[float] = []
    for root in raw_roots:
        if not dedup_roots or abs(root - dedup_roots[-1]) > 1e-5:
            dedup_roots.append(root)

    roots_dec = [Decimal(str(round(r, 8))) for r in dedup_roots]
    has_multi = len(roots_dec) > 1
    # Standard IRR tie-break: pick root closest to 0.0
    selected = min(roots_dec, key=lambda x: abs(x))
    return (selected, roots_dec, has_multi)


def compute_xirr(
    cashflows: Sequence[tuple[date, Decimal]],
    *,
    warn_multi_root: bool = True,
) -> Optional[Decimal]:
    """Compute annualized money-weighted return (XIRR, Excel convention).

    Sign convention (investor perspective):
      - Cash put INTO the portfolio (opening NAV, DEPOSIT) is negative (< 0).
      - Cash taken OUT of the portfolio (WITHDRAW, ending NAV) is positive (> 0).
    Scans a fine grid across (-0.99, 100.0) to detect multiple roots; returns None
    if cashflows do not contain both signs or no root exists.
    """
    selected, roots, has_multi = compute_xirr_with_diagnostics(cashflows)
    if has_multi and warn_multi_root:
        warnings.warn(
            f"Multiple XIRR roots detected ({[str(r) for r in roots]}); selecting root closest to 0 ({selected}).",
            RuntimeWarning,
            stacklevel=2,
        )
    return selected


def compute_branch_xirr(
    result: BranchResult,
    *,
    opening_nav_cny: Optional[Decimal] = None,
) -> Optional[Decimal]:
    """Compute XIRR directly from a BranchResult's snapshots (opening NAV + external flows + ending NAV)."""
    if not result.snapshots:
        return None
    snaps = sorted(result.snapshots, key=lambda s: s.snap_date)
    first_snap = snaps[0]
    last_snap = snaps[-1]
    cfs: list[tuple[date, Decimal]] = []
    # Opening value excluding day-0 external flow (or explicit opening_nav_cny if provided)
    opening_pre_flow = (
        opening_nav_cny
        if opening_nav_cny is not None
        else (first_snap.nav_cny - first_snap.net_external_flow_cny)
    )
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
    "DEFAULT_RISK_FREE_RATE",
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
    "compute_xirr_with_diagnostics",
    "summarize_c_ledger_by_category",
    "summarize_c_ledger_overall",
]
