"""Event-driven portfolio ledger & counterfactual fork engine (M3).


Pure standard-library implementation (no pandas/numpy).
Strictly reuses frozen M0 schema types and performs all accounting in Decimal
using raw (unadjusted) prices and daily FX rates.
"""


from __future__ import annotations


import bisect
from collections import defaultdict
from dataclasses import replace
from datetime import date
from decimal import Decimal, ROUND_DOWN
from typing import Any, Optional


from decision_replay.rules import (
    LedgerStateView,
    effective_trade_fee_raw,
    evaluate_buy_interception,
    evaluate_daily_alerts,
    evaluate_sell_routing,
    should_skip_event,
)
from decision_replay.schema import (
    BranchResult,
    Currency,
    DecisionFork,
    FxPoint,
    HoldingPosition,
    OpeningState,
    PricePoint,
    ReplaySnapshot,
    RuleInterventionLog,
    RulePolicy,
    Track,
    TransactionEvent,
    to_decimal,
)


_ZERO = Decimal("0")
_ONE = Decimal("1")
_TEN_THOUSAND = Decimal("10000")


_EVENT_ORDER: dict[str, int] = {
    "STOCK_SPLIT": 0,
    "IN_SPECIE_DISTRIBUTION": 1,
    "CASH_DIVIDEND": 2,
    "DEPOSIT": 3,
    "WITHDRAW": 3,
    "DEBT_BORROW": 3,
    "DEBT_REPAY": 3,
    "SELL": 4,
    "BUY": 5,
}


_CURRENCIES: tuple[Currency, ...] = ("CNY", "HKD", "USD")




def _parse_ratio(value: Any, default: str = "0") -> Decimal:
    """Parse a Decimal ratio, supporting exact fraction strings like '1/21'."""
    if value is None or value == "":
        return Decimal(default)
    if isinstance(value, Decimal):
        return value
    s = str(value).strip()
    if "/" in s:
        num_s, den_s = s.split("/", 1)
        den = Decimal(den_s.strip())
        if den == _ZERO:
            raise ValueError(f"Invalid zero denominator in ratio: {s!r}")
        return Decimal(num_s.strip()) / den
    return Decimal(s)




class MarketData:
    """In-memory raw price and FX store with forward-fill lookup."""


    def __init__(self, prices: list[PricePoint], fx_points: list[FxPoint]) -> None:
        raw_prices: dict[str, dict[date, Decimal]] = defaultdict(dict)
        all_dates: set[date] = set()
        for pt in prices:
            raw_prices[pt.symbol][pt.trade_date] = pt.close_raw
            all_dates.add(pt.trade_date)


        self._prices: dict[str, tuple[list[date], dict[date, Decimal]]] = {
            sym: (sorted(date_map.keys()), date_map)
            for sym, date_map in raw_prices.items()
        }


        raw_fx: dict[str, dict[date, Decimal]] = defaultdict(dict)
        fx_dates: set[date] = set()
        for fx in fx_points:
            raw_fx[fx.pair][fx.trade_date] = fx.rate
            fx_dates.add(fx.trade_date)


        self._fx: dict[str, tuple[list[date], dict[date, Decimal]]] = {
            pair: (sorted(date_map.keys()), date_map)
            for pair, date_map in raw_fx.items()
        }


        self._calendar: list[date] = sorted(all_dates if all_dates else fx_dates)


    def get_price_raw(self, dt: date, symbol: str) -> Decimal:
        """Return raw (unadjusted) close price for ``symbol`` on or before ``dt``."""
        entry = self._prices.get(symbol)
        if entry is None:
            raise KeyError(f"No price series found for symbol '{symbol}'")
        dates, price_map = entry
        idx = bisect.bisect_right(dates, dt) - 1
        if idx < 0:
            raise KeyError(
                f"No raw price available for symbol '{symbol}' on or before {dt.isoformat()}"
            )
        return price_map[dates[idx]]


    def get_fx(self, dt: date, currency: Currency) -> Decimal:
        """Return FX rate converting ``currency`` to CNY on or before ``dt``."""
        if currency == "CNY":
            return _ONE
        pair = f"{currency}_CNY"
        entry = self._fx.get(pair)
        if entry is None:
            raise KeyError(f"No FX series found for pair '{pair}'")
        dates, rate_map = entry
        idx = bisect.bisect_right(dates, dt) - 1
        if idx < 0:
            raise KeyError(
                f"No FX rate available for pair '{pair}' on or before {dt.isoformat()}"
            )
        return rate_map[dates[idx]]


    def trading_calendar(self, start: date, end: date) -> list[date]:
        """Return sorted trading dates within ``[start, end]`` inclusive."""
        if start > end or not self._calendar:
            return []
        lo = bisect.bisect_left(self._calendar, start)
        hi = bisect.bisect_right(self._calendar, end)
        return self._calendar[lo:hi]




def _inactive_prefix_policy(policy: RulePolicy, sleeve_mode: bool = False) -> RulePolicy:
    """Return a copy of policy with fork-specific interventions disabled prior to fork_date."""
    return replace(
        policy,
        basket_ratchet_enabled=False,
        enforce_basket_floor_on_buy=False,
        forbid_high_val_horizontal_swap=False,
        exclude_t_trade_sandbox=False,
        basket_proxy_symbol=None,
        basket_cash_annual_yield=_ZERO,
        basket_rebalance_band=None,
        basket_proxy_annual_drag=_ZERO,
        buy_scaling_mode="truncate",
        allow_negative_cash_auto_deposit=True if sleeve_mode else policy.allow_negative_cash_auto_deposit,
    )


def _proxy_unit_value_cny(dt: date, policy: RulePolicy, market: MarketData) -> Optional[Decimal]:
    if not policy.basket_proxy_symbol:
        return None
    px = market.get_price_raw(dt, policy.basket_proxy_symbol)
    fx = market.get_fx(dt, policy.basket_proxy_currency)
    return px * fx




def _merge_events(
    base_events: list[TransactionEvent],
    corporate_actions: list[TransactionEvent],
    fork: DecisionFork,
) -> list[TransactionEvent]:
    """Combine base events, corporate actions, and fork overrides without mutating inputs."""
    override_by_id: dict[str, TransactionEvent] = {
        ov.event_id: ov for ov in fork.overrides if ov.trade_date >= fork.fork_date
    }
    consumed_overrides: set[str] = set()


    merged: list[TransactionEvent] = []
    for ev in base_events:
        if ev.event_id in override_by_id and ev.trade_date >= fork.fork_date:
            merged.append(override_by_id[ev.event_id])
            consumed_overrides.add(ev.event_id)
        else:
            merged.append(ev)


    for ca in corporate_actions:
        if ca.event_id in override_by_id and ca.trade_date >= fork.fork_date:
            merged.append(override_by_id[ca.event_id])
            consumed_overrides.add(ca.event_id)
        else:
            merged.append(ca)


    for ov in fork.overrides:
        if ov.event_id not in consumed_overrides:
            merged.append(ov)


    return merged




def _compute_holdings_valuation(
    dt: date,
    holdings: dict[str, HoldingPosition],
    market: MarketData,
    price_overrides: Optional[dict[str, Decimal]] = None,
) -> tuple[Decimal, Decimal, Decimal, Decimal, dict[str, Decimal]]:
    """Value all holdings in CNY using raw prices and daily FX.


    Returns ``(main_equity_cny, basket_equity_cny, living_equity_cny, vc_equity_cny, mv_by_symbol)``.
    """
    main_eq = _ZERO
    basket_eq = _ZERO
    living_eq = _ZERO
    vc_eq = _ZERO
    mv_by_symbol: dict[str, Decimal] = {}


    for sym, pos in holdings.items():
        if pos.shares <= _ZERO:
            continue
        if price_overrides is not None and sym in price_overrides:
            px = price_overrides[sym]
        else:
            px = market.get_price_raw(dt, sym)
        fx = market.get_fx(dt, pos.currency)
        mv_cny = pos.shares * px * fx
        mv_by_symbol[sym] = mv_cny
        if pos.track == "MAIN_T1":
            main_eq += mv_cny
        elif pos.track == "BASKET_T2":
            basket_eq += mv_cny
        elif pos.track == "LIVING_POOL":
            living_eq += mv_cny
        elif pos.track == "VC_T3":
            vc_eq += mv_cny


    return (main_eq, basket_eq, living_eq, vc_eq, mv_by_symbol)


def _split_cash_and_overdraft_cny(
    dt: date,
    cash: dict[Currency, Decimal],
    market: MarketData,
) -> tuple[Decimal, Decimal]:
    """Split multi-currency cash into non-negative free cash and overdraft liability (both >= 0)."""
    pos_cny = _ZERO
    neg_cny = _ZERO
    for ccy, amt in cash.items():
        if amt > _ZERO:
            pos_cny += amt * market.get_fx(dt, ccy)
        elif amt < _ZERO:
            neg_cny += (-amt) * market.get_fx(dt, ccy)
    return (pos_cny, neg_cny)




def _compute_cash_or_liab_cny(
    dt: date,
    balances: dict[Currency, Decimal],
    market: MarketData,
) -> Decimal:
    total = _ZERO
    for ccy, amt in balances.items():
        if amt != _ZERO:
            total += amt * market.get_fx(dt, ccy)
    return total




def _event_fx(ev: TransactionEvent, dt: date, market: MarketData) -> Decimal:
    return ev.fx_to_cny if ev.fx_to_cny is not None else market.get_fx(dt, ev.currency)




def _event_amount_raw(ev: TransactionEvent) -> Decimal:
    if ev.gross_amount is not None:
        return ev.gross_amount
    if ev.quantity != _ZERO and ev.price != _ZERO:
        return ev.quantity * ev.price
    return ev.quantity




def _compute_twr_return(
    curr_val: Decimal,
    prev_val: Optional[Decimal],
    net_flow: Decimal,
) -> Decimal:
    """Compute exact single-day TWR return immune to external cash flows."""
    if prev_val is None:
        return _ZERO
    if prev_val > _ZERO:
        denom = prev_val + max(_ZERO, net_flow)
        if denom > _ZERO:
            return (curr_val - prev_val - net_flow) / denom
        return _ZERO
    if prev_val == _ZERO and net_flow > _ZERO:
        return (curr_val - net_flow) / net_flow
    return _ZERO




def replay_branch(
    base_events: list[TransactionEvent],
    corporate_actions: list[TransactionEvent],
    opening: OpeningState,
    market: MarketData,
    fork: DecisionFork,
    end_date: Optional[date] = None,
    reference_snapshots: Optional[dict[date, ReplaySnapshot]] = None,
    auto_deposit_log: Optional[list[TransactionEvent]] = None,
) -> BranchResult:
    """Replay a single counterfactual branch from ``opening.as_of`` to ``end_date``."""
    # Isolated working state (never mutates opening or inputs)
    cash: dict[Currency, Decimal] = {
        "CNY": opening.cash.get("CNY", _ZERO),
        "HKD": opening.cash.get("HKD", _ZERO),
        "USD": opening.cash.get("USD", _ZERO),
    }
    liabilities: dict[Currency, Decimal] = {
        "CNY": opening.liabilities.get("CNY", _ZERO),
        "HKD": opening.liabilities.get("HKD", _ZERO),
        "USD": opening.liabilities.get("USD", _ZERO),
    }
    holdings: dict[str, HoldingPosition] = dict(opening.holdings)
    living_pool_cny: Decimal = opening.living_pool_cny
    basket_cash_cny: Decimal = opening.basket_cash_cny


    all_events = _merge_events(base_events, corporate_actions, fork)
    start_date = opening.as_of


    if end_date is not None:
        final_end_date = end_date
    else:
        candidates: list[date] = [start_date]
        for ev in all_events:
            if ev.trade_date >= start_date:
                candidates.append(ev.trade_date)
        cal_all = market.trading_calendar(start_date, date.max)
        if cal_all:
            candidates.append(cal_all[-1])
        final_end_date = max(candidates)


    # Group in-range events by trade_date with deterministic intraday priority
    events_by_date: dict[date, list[tuple[int, int, TransactionEvent]]] = defaultdict(list)
    for seq_idx, ev in enumerate(all_events):
        if start_date <= ev.trade_date <= final_end_date:
            prio = _EVENT_ORDER.get(ev.event_type, 99)
            events_by_date[ev.trade_date].append((prio, seq_idx, ev))


    cal_dates = set(market.trading_calendar(start_date, final_end_date))
    cal_dates.update(events_by_date.keys())
    if start_date <= final_end_date:
        cal_dates.add(start_date)
    replay_dates = sorted(cal_dates)


    prefix_policy = _inactive_prefix_policy(fork.policy, sleeve_mode=opening.sleeve_mode)


    snapshots: list[ReplaySnapshot] = []
    executed_events: list[TransactionEvent] = []
    interventions: list[RuleInterventionLog] = []
    recent_sells: list[TransactionEvent] = []


    cumulative_net_deposits_cny = _ZERO
    prev_nav: Optional[Decimal] = None
    twr_index = _ONE
    twr_peak = _ONE


    prev_main_equity: Optional[Decimal] = None
    main_twr_index = _ONE
    main_twr_peak = _ONE


    basket_high_water_cny = basket_cash_cny
    basket_proxy_units = _ZERO
    basket_proxy_initialized = False
    prev_basket_total: Optional[Decimal] = None
    basket_twr_index = _ONE
    basket_twr_peak = _ONE
    prev_dt: Optional[date] = None

    def _proxy_trade_friction_rate(pol: RulePolicy) -> Decimal:
        rate = max(_ZERO, pol.basket_proxy_fee_bps) / _TEN_THOUSAND
        if pol.basket_proxy_currency != "CNY" and pol.fx_spread_bps > _ZERO:
            rate += pol.fx_spread_bps / _TEN_THOUSAND
        return min(rate, Decimal("0.5"))

    def _deposit_to_basket(
        amt_cny: Decimal,
        cur_dt: date,
        pol: RulePolicy,
        *,
        count_flow: bool = True,
    ) -> None:
        nonlocal basket_cash_cny, basket_proxy_units, daily_basket_net_flow_cny
        if amt_cny <= _ZERO:
            return
        if count_flow:
            daily_basket_net_flow_cny += amt_cny
        unit_val = _proxy_unit_value_cny(cur_dt, pol, market)
        w = max(_ZERO, min(_ONE, pol.basket_proxy_weight))
        if unit_val is not None and unit_val > _ZERO and w > _ZERO:
            to_proxy = amt_cny * w
            fric = _proxy_trade_friction_rate(pol)
            basket_proxy_units += (to_proxy * (_ONE - fric)) / unit_val
            basket_cash_cny += amt_cny - to_proxy
        else:
            basket_cash_cny += amt_cny

    def _basket_liquid_value_cny(cur_dt: date, pol: RulePolicy) -> Decimal:
        unit_val = _proxy_unit_value_cny(cur_dt, pol, market)
        proxy_mv = (basket_proxy_units * unit_val) if (unit_val is not None and basket_proxy_units > _ZERO) else _ZERO
        return basket_cash_cny + proxy_mv

    def _draw_from_basket(need_cny: Decimal, max_allowed_cny: Decimal, cur_dt: date, pol: RulePolicy) -> Decimal:
        nonlocal basket_cash_cny, basket_proxy_units, daily_basket_net_flow_cny
        target = min(need_cny, max_allowed_cny)
        if target <= _ZERO:
            return _ZERO
        unit_val = _proxy_unit_value_cny(cur_dt, pol, market)
        proxy_mv = (
            basket_proxy_units * unit_val
            if (unit_val is not None and unit_val > _ZERO and basket_proxy_units > _ZERO)
            else _ZERO
        )
        cash_avail = max(_ZERO, basket_cash_cny)
        total_liquid = cash_avail + proxy_mv
        if total_liquid <= _ZERO:
            return _ZERO

        draw_total = min(target, total_liquid)
        # Proportional withdrawal preserves cash/ETF risk split and prevents weight drift
        cash_share = cash_avail / total_liquid
        from_cash = min(cash_avail, draw_total * cash_share)
        rem_proxy_need = max(_ZERO, draw_total - from_cash)

        drawn = _ZERO
        if from_cash > _ZERO:
            basket_cash_cny -= from_cash
            drawn += from_cash

        if rem_proxy_need > _ZERO and proxy_mv > _ZERO and unit_val is not None and unit_val > _ZERO:
            fric = _proxy_trade_friction_rate(pol)
            gross_needed = rem_proxy_need / (_ONE - fric) if fric > _ZERO else rem_proxy_need
            gross_sold = min(proxy_mv, gross_needed)
            net_from_proxy = gross_sold * (_ONE - fric)
            basket_proxy_units -= gross_sold / unit_val
            if basket_proxy_units < Decimal("1e-12"):
                basket_proxy_units = _ZERO
            drawn += net_from_proxy

        daily_basket_net_flow_cny -= drawn
        return drawn

    def _causal_scaling_factor(val_dt: date, pol: RulePolicy, cur_active_cny: Decimal, cur_investable_cny: Decimal) -> Decimal:
        if pol.buy_scaling_mode != "proportional":
            return _ONE
        if reference_snapshots is not None:
            ref_snap = reference_snapshots.get(val_dt)
            if ref_snap is not None:
                ref_active = ref_snap.main_equity_cny + max(_ZERO, ref_snap.free_cash_cny)
                if ref_active > _ZERO:
                    ratio = cur_active_cny / ref_active
                    return max(_ZERO, min(Decimal("1.5"), ratio))
        if cur_investable_cny > _ZERO:
            ratio = cur_active_cny / cur_investable_cny
            return max(_ZERO, min(_ONE, ratio))
        return _ONE

    for dt in replay_dates:
        active_policy = fork.policy if dt >= fork.fork_date else prefix_policy
        daily_net_external_flow_cny = _ZERO
        daily_main_net_flow_cny = _ZERO
        daily_basket_net_flow_cny = _ZERO

        # Daily accruals (MMF yield, ETF annual tax/tracking drag, debt/overdraft interest)
        if prev_dt is not None:
            delta_days = (dt - prev_dt).days
            if delta_days > 0:
                year_frac = Decimal(delta_days) / Decimal("365")
                if basket_cash_cny > _ZERO and active_policy.basket_cash_annual_yield > _ZERO:
                    basket_cash_cny *= _ONE + active_policy.basket_cash_annual_yield * year_frac
                if basket_proxy_units > _ZERO and active_policy.basket_proxy_annual_drag > _ZERO:
                    drag = max(_ZERO, _ONE - active_policy.basket_proxy_annual_drag * year_frac)
                    basket_proxy_units *= drag
                if active_policy.debt_annual_interest_rate > _ZERO:
                    interest_mult = _ONE + active_policy.debt_annual_interest_rate * year_frac
                    for ccy in _CURRENCIES:
                        if liabilities[ccy] > _ZERO:
                            liabilities[ccy] *= interest_mult
                        if cash[ccy] < _ZERO:
                            cash[ccy] *= interest_mult

        # On first active day with basket_proxy_symbol, invest opening basket_cash_cny per weight
        if not basket_proxy_initialized and active_policy.basket_proxy_symbol:
            basket_proxy_initialized = True
            if basket_cash_cny > _ZERO:
                unit_val = _proxy_unit_value_cny(dt, active_policy, market)
                w = max(_ZERO, min(_ONE, active_policy.basket_proxy_weight))
                if unit_val is not None and unit_val > _ZERO and w > _ZERO:
                    to_proxy = basket_cash_cny * w
                    fric = _proxy_trade_friction_rate(active_policy)
                    basket_proxy_units += (to_proxy * (_ONE - fric)) / unit_val
                    basket_cash_cny -= to_proxy


        day_items = events_by_date.get(dt, [])
        day_items.sort(key=lambda item: (item[0], item[1]))


        for _, _, ev in day_items:
            skip, reason = should_skip_event(ev, fork)
            if skip:
                est_amt_cny = _ZERO
                try:
                    est_amt_cny = (_event_amount_raw(ev) + ev.fee) * _event_fx(ev, dt, market)
                except KeyError:
                    est_amt_cny = _ZERO
                interventions.append(
                    RuleInterventionLog(
                        snap_date=dt,
                        branch_id=fork.fork_id,
                        event_id=ev.event_id,
                        rule_code=reason or "SKIPPED",
                        action_taken="SKIP",
                        symbol=ev.symbol,
                        amount_cny=est_amt_cny,
                        detail=f"Event {ev.event_id} ({ev.event_type}) skipped by {reason}",
                    )
                )
                continue


            etype = ev.event_type


            # 1. STOCK_SPLIT (supports both split_ratio and bonus_shares via ev.quantity)
            if etype == "STOCK_SPLIT":
                share_receipt_kind = ev.extra.get("share_receipt_kind")
                raw_ratio = ev.extra.get("split_ratio")
                has_ratio = raw_ratio is not None and str(raw_ratio).strip() != ""
                if not has_ratio and share_receipt_kind != "bonus_shares":
                    raise ValueError(
                        f"STOCK_SPLIT event {ev.event_id} ({ev.symbol}) missing required "
                        f"extra['split_ratio'] (or extra['share_receipt_kind']='bonus_shares')"
                    )
                if not ev.symbol or ev.symbol not in holdings:
                    continue
                pos = holdings[ev.symbol]
                if pos.shares <= _ZERO:
                    continue
                if has_ratio:
                    split_ratio = _parse_ratio(raw_ratio, default="0")
                    if split_ratio <= _ZERO:
                        raise ValueError(f"Invalid split_ratio {split_ratio} for event {ev.event_id}")
                    holdings[ev.symbol] = HoldingPosition(
                        symbol=pos.symbol,
                        shares=pos.shares * split_ratio,
                        avg_cost_raw=pos.avg_cost_raw / split_ratio,
                        currency=pos.currency,
                        track=pos.track,
                    )
                else:
                    if ev.quantity <= _ZERO:
                        raise ValueError(
                            f"STOCK_SPLIT bonus_shares event {ev.event_id} ({ev.symbol}) requires quantity > 0"
                        )
                    new_shares = pos.shares + ev.quantity
                    new_avg_cost = (pos.shares * pos.avg_cost_raw) / new_shares
                    holdings[ev.symbol] = HoldingPosition(
                        symbol=pos.symbol,
                        shares=new_shares,
                        avg_cost_raw=new_avg_cost,
                        currency=pos.currency,
                        track=pos.track,
                    )
                executed_events.append(ev)
                continue


            # 2. IN_SPECIE_DISTRIBUTION (e.g. Tencent 21-for-1 JD/Meituan)
            if etype == "IN_SPECIE_DISTRIBUTION":
                raw_dist_symbol = ev.extra.get("dist_symbol")
                raw_dist_ratio = ev.extra.get("dist_ratio")
                if not raw_dist_symbol or raw_dist_ratio is None or str(raw_dist_ratio).strip() == "":
                    raise ValueError(
                        f"IN_SPECIE_DISTRIBUTION event {ev.event_id} ({ev.symbol}) missing required "
                        f"extra['dist_symbol'] or extra['dist_ratio']"
                    )
                if not ev.symbol or ev.symbol not in holdings:
                    continue
                pos = holdings[ev.symbol]
                if pos.shares <= _ZERO:
                    continue
                dist_symbol = str(raw_dist_symbol)
                dist_ratio = _parse_ratio(raw_dist_ratio)
                if dist_ratio <= _ZERO:
                    raise ValueError(f"Invalid dist_ratio {dist_ratio} for event {ev.event_id}")
                dist_currency: Currency = ev.extra.get("dist_currency", pos.currency)
                dist_track: Track = ev.extra.get("dist_track", pos.track)


                dist_ex_open_price = to_decimal(ev.extra.get("dist_ex_open_price", ev.price))
                if dist_ex_open_price <= _ZERO:
                    dist_ex_open_price = market.get_price_raw(dt, dist_symbol)
                fractional_cash_price = to_decimal(
                    ev.extra.get("fractional_cash_price", dist_ex_open_price)
                )


                entitled = pos.shares * dist_ratio
                whole_shares = entitled.to_integral_value(rounding=ROUND_DOWN)
                fractional_shares = entitled - whole_shares


                if whole_shares > _ZERO:
                    if dist_symbol in holdings:
                        existing = holdings[dist_symbol]
                        total_sh = existing.shares + whole_shares
                        new_avg = (
                            existing.shares * existing.avg_cost_raw
                            + whole_shares * dist_ex_open_price
                        ) / total_sh
                        holdings[dist_symbol] = HoldingPosition(
                            symbol=dist_symbol,
                            shares=total_sh,
                            avg_cost_raw=new_avg,
                            currency=existing.currency,
                            track=existing.track,
                        )
                    else:
                        holdings[dist_symbol] = HoldingPosition(
                            symbol=dist_symbol,
                            shares=whole_shares,
                            avg_cost_raw=dist_ex_open_price,
                            currency=dist_currency,
                            track=dist_track,
                        )


                if fractional_shares > _ZERO:
                    frac_cash_raw = fractional_shares * fractional_cash_price
                    cash[dist_currency] += frac_cash_raw
                    if pos.track == "MAIN_T1":
                        daily_main_net_flow_cny -= frac_cash_raw * market.get_fx(dt, dist_currency)


                executed_events.append(ev)
                continue


            # 3. CASH_DIVIDEND
            if etype == "CASH_DIVIDEND":
                if ev.gross_amount is not None:
                    net_div_raw = ev.gross_amount - ev.fee
                else:
                    if not ev.symbol or ev.symbol not in holdings:
                        continue
                    pos = holdings[ev.symbol]
                    if pos.shares <= _ZERO:
                        continue
                    tax_rate = to_decimal(ev.extra.get("tax_rate", "0"))
                    net_div_raw = pos.shares * ev.price * (_ONE - tax_rate) - ev.fee

                div_fx = _event_fx(ev, dt, market)
                div_cny = net_div_raw * div_fx
                if ev.track == "LIVING_POOL":
                    living_pool_cny += div_cny
                elif ev.track == "BASKET_T2":
                    # Internal return of BASKET_T2: deploy at target proxy weight without counting as external flow
                    _deposit_to_basket(div_cny, dt, active_policy, count_flow=False)
                else:
                    cash[ev.currency] += net_div_raw
                    if ev.track == "MAIN_T1":
                        daily_main_net_flow_cny -= div_cny


                executed_events.append(ev)
                continue


            # 4. DEPOSIT / WITHDRAW / DEBT_BORROW / DEBT_REPAY
            if etype == "DEPOSIT":
                amount_raw = _event_amount_raw(ev)
                net_raw = amount_raw - ev.fee
                fx = _event_fx(ev, dt, market)
                flow_cny = net_raw * fx
                if ev.track == "LIVING_POOL":
                    living_pool_cny += flow_cny
                elif ev.track == "BASKET_T2":
                    _deposit_to_basket(flow_cny, dt, active_policy)
                else:
                    cash[ev.currency] += net_raw
                daily_net_external_flow_cny += flow_cny
                cumulative_net_deposits_cny += flow_cny
                executed_events.append(ev)
                continue


            if etype == "WITHDRAW":
                amount_raw = _event_amount_raw(ev)
                out_raw = amount_raw + ev.fee
                fx = _event_fx(ev, dt, market)
                flow_cny = -(out_raw * fx)
                if ev.track == "LIVING_POOL":
                    living_pool_cny -= out_raw * fx
                elif ev.track == "BASKET_T2":
                    out_cny = out_raw * fx
                    drawn = _draw_from_basket(out_cny, _basket_liquid_value_cny(dt, active_policy), dt, active_policy)
                    if drawn < out_cny:
                        basket_cash_cny -= (out_cny - drawn)
                        daily_basket_net_flow_cny -= (out_cny - drawn)
                else:
                    cash[ev.currency] -= out_raw
                daily_net_external_flow_cny += flow_cny
                cumulative_net_deposits_cny += flow_cny
                executed_events.append(ev)
                continue


            if etype == "DEBT_BORROW":
                amount_raw = _event_amount_raw(ev)
                cash[ev.currency] += amount_raw - ev.fee
                liabilities[ev.currency] += amount_raw
                executed_events.append(ev)
                continue


            if etype == "DEBT_REPAY":
                amount_raw = _event_amount_raw(ev)
                cash[ev.currency] -= amount_raw + ev.fee
                liabilities[ev.currency] = max(_ZERO, liabilities[ev.currency] - amount_raw)
                executed_events.append(ev)
                continue


            # 5. SELL
            if etype == "SELL":
                if not ev.symbol or ev.symbol not in holdings:
                    continue
                pos = holdings[ev.symbol]
                val_dt = prev_dt if prev_dt is not None else dt
                px_override = {ev.symbol: ev.price} if (ev.symbol and ev.price > _ZERO) else None

                intended_sell_qty = ev.quantity
                if active_policy.buy_scaling_mode == "proportional" and pos.track == "MAIN_T1":
                    p_main_eq, p_basket_eq, p_living_eq, p_vc_eq, _ = _compute_holdings_valuation(
                        val_dt, holdings, market, price_overrides=px_override
                    )
                    p_pos_cash, p_neg_cash = _split_cash_and_overdraft_cny(val_dt, cash, market)
                    p_liab = _compute_cash_or_liab_cny(val_dt, liabilities, market) + p_neg_cash
                    p_basket_total = _basket_liquid_value_cny(val_dt, active_policy) + p_basket_eq
                    p_investable = max(_ZERO, p_basket_total + p_pos_cash + p_main_eq + p_vc_eq - p_liab)
                    scale = _causal_scaling_factor(val_dt, active_policy, p_main_eq + p_pos_cash, p_investable)
                    intended_sell_qty = (ev.quantity * scale).to_integral_value(rounding=ROUND_DOWN)

                sell_qty = min(intended_sell_qty, pos.shares)
                if sell_qty <= _ZERO:
                    continue


                fx = _event_fx(ev, dt, market)
                if ev.gross_amount is not None and sell_qty == ev.quantity:
                    gross_raw = ev.gross_amount
                else:
                    gross_raw = sell_qty * ev.price
                eff_fee_raw = effective_trade_fee_raw(ev, gross_raw, active_policy)
                net_proceeds_raw = gross_raw - eff_fee_raw
                net_proceeds_cny = net_proceeds_raw * fx


                rem_shares = pos.shares - sell_qty
                if rem_shares <= _ZERO:
                    del holdings[ev.symbol]
                else:
                    holdings[ev.symbol] = HoldingPosition(
                        symbol=pos.symbol,
                        shares=rem_shares,
                        avg_cost_raw=pos.avg_cost_raw,
                        currency=pos.currency,
                        track=pos.track,
                    )


                if (
                    active_policy.basket_ratchet_enabled
                    and ev.track == "MAIN_T1"
                    and net_proceeds_cny > _ZERO
                ):
                    ratio = max(_ZERO, min(_ONE, active_policy.basket_ratchet_inflow_ratio))
                    to_basket_cny = net_proceeds_cny * ratio

                    if to_basket_cny > _ZERO and (
                        active_policy.basket_ratchet_cap_nav_pct is not None
                        or active_policy.basket_ratchet_cap_cny is not None
                    ):
                        # Causal intraday valuation using prev_dt close (+ observed ev.price) to prevent look-ahead bias
                        (
                            s_main_eq,
                            s_basket_eq,
                            s_living_eq,
                            s_vc_eq,
                            _,
                        ) = _compute_holdings_valuation(
                            val_dt, holdings, market, price_overrides=px_override
                        )
                        s_pos_cash, s_neg_cash = _split_cash_and_overdraft_cny(val_dt, cash, market)
                        s_liab = _compute_cash_or_liab_cny(val_dt, liabilities, market) + s_neg_cash
                        s_basket_total = _basket_liquid_value_cny(val_dt, active_policy) + s_basket_eq
                        s_nav = (
                            living_pool_cny
                            + s_living_eq
                            + s_basket_total
                            + s_pos_cash
                            + s_main_eq
                            + s_vc_eq
                            + net_proceeds_cny
                            - s_liab
                        )
                        cap_room = to_basket_cny
                        if active_policy.basket_ratchet_cap_nav_pct is not None and s_nav > _ZERO:
                            cap_room = min(
                                cap_room,
                                max(_ZERO, s_nav * active_policy.basket_ratchet_cap_nav_pct - s_basket_total),
                            )
                        if active_policy.basket_ratchet_cap_cny is not None:
                            cap_room = min(
                                cap_room,
                                max(_ZERO, active_policy.basket_ratchet_cap_cny - s_basket_total),
                            )
                        to_basket_cny = max(_ZERO, min(to_basket_cny, cap_room))

                    if to_basket_cny > _ZERO:
                        dest_track = evaluate_sell_routing(
                            ev,
                            to_basket_cny,
                            active_policy,
                            logs=interventions,
                            branch_id=fork.fork_id,
                        )
                        fx_spread = (
                            max(_ZERO, active_policy.fx_spread_bps) / _TEN_THOUSAND
                            if ev.currency != "CNY"
                            else _ZERO
                        )
                        _deposit_to_basket(to_basket_cny * (_ONE - fx_spread), dt, active_policy)
                        rem_cny = net_proceeds_cny - to_basket_cny
                        if rem_cny > _ZERO:
                            cash[ev.currency] += rem_cny / fx
                    else:
                        dest_track = ev.track
                        cash[ev.currency] += net_proceeds_raw
                else:
                    dest_track = evaluate_sell_routing(
                        ev,
                        net_proceeds_cny,
                        active_policy,
                        logs=interventions,
                        branch_id=fork.fork_id,
                    )
                    if dest_track == "BASKET_T2":
                        fx_spread = (
                            max(_ZERO, active_policy.fx_spread_bps) / _TEN_THOUSAND
                            if ev.currency != "CNY"
                            else _ZERO
                        )
                        _deposit_to_basket(net_proceeds_cny * (_ONE - fx_spread), dt, active_policy)
                    elif dest_track == "LIVING_POOL":
                        living_pool_cny += net_proceeds_cny
                    else:
                        cash[ev.currency] += net_proceeds_raw


                if pos.track == "MAIN_T1":
                    daily_main_net_flow_cny -= net_proceeds_cny
                    recent_sells.append(ev)
                elif pos.track == "BASKET_T2" and dest_track != "BASKET_T2":
                    daily_basket_net_flow_cny -= net_proceeds_cny


                exec_ev = (
                    ev
                    if (sell_qty == ev.quantity and eff_fee_raw == ev.fee)
                    else replace(ev, quantity=sell_qty, gross_amount=gross_raw, fee=eff_fee_raw)
                )
                executed_events.append(exec_ev)
                continue


            # 6. BUY
            if etype == "BUY":
                if not ev.symbol or ev.quantity <= _ZERO:
                    continue


                fx = _event_fx(ev, dt, market)
                val_dt = prev_dt if prev_dt is not None else dt
                px_override = {ev.symbol: ev.price} if (ev.symbol and ev.price > _ZERO) else None

                # Causal intraday state view using prev_dt close (+ observed ev.price) to eliminate look-ahead bias
                (
                    cur_main_eq,
                    cur_basket_eq,
                    cur_living_eq,
                    cur_vc_eq,
                    cur_mv_map,
                ) = _compute_holdings_valuation(
                    val_dt, holdings, market, price_overrides=px_override
                )
                cur_free_cash_cny, cur_overdraft_cny = _split_cash_and_overdraft_cny(val_dt, cash, market)
                cur_liab_cny = _compute_cash_or_liab_cny(val_dt, liabilities, market) + cur_overdraft_cny
                cur_living_total = living_pool_cny + cur_living_eq
                cur_basket_total = _basket_liquid_value_cny(val_dt, active_policy) + cur_basket_eq
                cur_nav_cny = (
                    cur_living_total
                    + cur_basket_total
                    + cur_free_cash_cny
                    + cur_main_eq
                    + cur_vc_eq
                    - cur_liab_cny
                )
                cur_basket_hwm = max(basket_high_water_cny, cur_basket_total)
                # Unified basket_drawdown_pct = basket_twr_dd (identical to EOD definition)
                tentative_basket_ret = _compute_twr_return(
                    cur_basket_total, prev_basket_total, daily_basket_net_flow_cny
                )
                tentative_basket_twr = basket_twr_index * (_ONE + tentative_basket_ret)
                tentative_basket_peak = max(basket_twr_peak, tentative_basket_twr)
                cur_basket_dd = (
                    (tentative_basket_twr / tentative_basket_peak - _ONE)
                    if tentative_basket_peak > _ZERO
                    else _ZERO
                )
                tentative_main_ret = _compute_twr_return(
                    cur_main_eq, prev_main_equity, daily_main_net_flow_cny
                )
                tentative_main_twr = main_twr_index * (_ONE + tentative_main_ret)
                tentative_main_peak = max(main_twr_peak, tentative_main_twr)
                cur_main_dd = (
                    (tentative_main_twr / tentative_main_peak - _ONE)
                    if tentative_main_peak > _ZERO
                    else _ZERO
                )
                cur_max_w = (
                    max((mv / cur_nav_cny for mv in cur_mv_map.values()), default=_ZERO)
                    if cur_nav_cny > _ZERO
                    else _ZERO
                )


                intraday_view = LedgerStateView(
                    branch_id=fork.fork_id,
                    snap_date=dt,
                    nav_cny=cur_nav_cny,
                    living_pool_cny=cur_living_total,
                    basket_cny=cur_basket_total,
                    basket_high_water_cny=cur_basket_hwm,
                    main_equity_cny=cur_main_eq,
                    free_cash_cny=cur_free_cash_cny,
                    main_drawdown_pct=cur_main_dd,
                    basket_drawdown_pct=cur_basket_dd,
                    max_single_weight=cur_max_w,
                    fx_to_cny=fx,
                )

                # Optional proportional buy scaling mode (tests upper/lower bound of fixed-script bias)
                eval_ev = ev
                if active_policy.buy_scaling_mode == "proportional" and ev.track == "MAIN_T1":
                    cur_investable = max(_ZERO, cur_nav_cny - cur_living_total)
                    scale = _causal_scaling_factor(
                        val_dt, active_policy, cur_main_eq + cur_free_cash_cny, cur_investable
                    )
                    if scale != _ONE:
                        scaled_qty = (ev.quantity * scale).to_integral_value(rounding=ROUND_DOWN)
                        if scaled_qty <= _ZERO:
                            continue
                        scaled_gross = scaled_qty * ev.price
                        scaled_fee = ev.fee * scale if ev.fee > _ZERO else _ZERO
                        eval_ev = replace(ev, quantity=scaled_qty, gross_amount=scaled_gross, fee=scaled_fee)


                action, approved_qty, buy_logs = evaluate_buy_interception(
                    eval_ev, intraday_view, active_policy, recent_sells
                )
                interventions.extend(buy_logs)


                if action == "SKIP_TO_BASKET":
                    intended_gross = (
                        eval_ev.gross_amount if eval_ev.gross_amount is not None else eval_ev.quantity * eval_ev.price
                    )
                    intended_raw = intended_gross + effective_trade_fee_raw(eval_ev, intended_gross, active_policy)
                    if cash[ev.currency] > _ZERO and intended_raw > _ZERO:
                        move_raw = min(cash[ev.currency], intended_raw)
                        cash[ev.currency] -= move_raw
                        fx_spread = (
                            max(_ZERO, active_policy.fx_spread_bps) / _TEN_THOUSAND
                            if ev.currency != "CNY"
                            else _ZERO
                        )
                        _deposit_to_basket(move_raw * fx * (_ONE - fx_spread), dt, active_policy)
                    continue


                if action == "SKIP_BASKET_FLOOR" or approved_qty <= _ZERO:
                    continue


                if approved_qty == eval_ev.quantity and eval_ev.gross_amount is not None:
                    gross_raw = eval_ev.gross_amount
                else:
                    gross_raw = approved_qty * eval_ev.price
                eff_fee_raw = effective_trade_fee_raw(eval_ev, gross_raw, active_policy)
                total_cost_raw = gross_raw + eff_fee_raw
                remaining_raw = total_cost_raw
                fx_spread = max(_ZERO, active_policy.fx_spread_bps) / _TEN_THOUSAND


                # Funding waterfall:
                # (1) Same-currency free cash
                if cash[ev.currency] > _ZERO and remaining_raw > _ZERO:
                    used_same = min(cash[ev.currency], remaining_raw)
                    cash[ev.currency] -= used_same
                    remaining_raw -= used_same


                # (2) Other-currency positive free cash (with optional cross-currency fx_spread_bps)
                if remaining_raw > _ZERO:
                    for other_ccy in _CURRENCIES:
                        if other_ccy == ev.currency or remaining_raw <= _ZERO:
                            continue
                        if cash[other_ccy] > _ZERO:
                            other_fx = market.get_fx(dt, other_ccy)
                            avail_cny = cash[other_ccy] * other_fx
                            need_cny = remaining_raw * fx
                            deliverable_cny = avail_cny / (_ONE + fx_spread)
                            deliver_cny = min(deliverable_cny, need_cny)
                            deduct_cny = deliver_cny * (_ONE + fx_spread)
                            cash[other_ccy] -= deduct_cny / other_fx
                            remaining_raw -= deliver_cny / fx


                # (3) Basket liquidity (cash + ETF proxy, strictly preserving inviolable basket_floor_cny when enforced)
                cur_basket_liquid = _basket_liquid_value_cny(dt, active_policy)
                if remaining_raw > _ZERO and cur_basket_liquid > _ZERO and ev.track in ("MAIN_T1", "BASKET_T2"):
                    if ev.track == "BASKET_T2":
                        max_basket_draw = cur_basket_liquid
                    elif active_policy.enforce_basket_floor_on_buy:
                        if active_policy.basket_ratchet_enabled and cur_main_dd > active_policy.deep_bear_reflow_dd:
                            max_basket_draw = _ZERO
                        else:
                            # Use min of causal val_dt and live dt headroom so floor is never violated
                            live_basket_total = cur_basket_liquid + cur_basket_eq
                            max_basket_draw = min(
                                cur_basket_liquid,
                                max(_ZERO, min(cur_basket_total, live_basket_total) - active_policy.basket_floor_cny),
                            )
                    else:
                        max_basket_draw = cur_basket_liquid

                    if max_basket_draw > _ZERO:
                        cross_spread = fx_spread if ev.currency != "CNY" else _ZERO
                        need_cny = remaining_raw * fx * (_ONE + cross_spread)
                        use_basket_cny = _draw_from_basket(need_cny, max_basket_draw, dt, active_policy)
                        delivered_cny = use_basket_cny / (_ONE + cross_spread)
                        remaining_raw = max(_ZERO, remaining_raw - delivered_cny / fx)


                # (4) Sleeve-mode auto-deposit or negative cash (tracked as overdraft liability at EOD)
                if remaining_raw > _ZERO:
                    if active_policy.allow_negative_cash_auto_deposit:
                        auto_dep_cny = remaining_raw * fx
                        daily_net_external_flow_cny += auto_dep_cny
                        cumulative_net_deposits_cny += auto_dep_cny
                        if auto_deposit_log is not None:
                            auto_deposit_log.append(
                                TransactionEvent(
                                    event_id=f"inferred_dep_{dt.isoformat()}_{ev.event_id}",
                                    trade_date=dt,
                                    event_type="DEPOSIT",
                                    track="MAIN_T1",
                                    currency=ev.currency,
                                    gross_amount=remaining_raw,
                                    note=f"Inferred deposit to cover {ev.event_id} ({ev.symbol})",
                                )
                            )
                        remaining_raw = _ZERO
                    else:
                        cash[ev.currency] -= remaining_raw
                        remaining_raw = _ZERO


                # Update holdings with weighted-average raw cost basis (incl. fee)
                if ev.symbol in holdings:
                    existing = holdings[ev.symbol]
                    new_shares = existing.shares + approved_qty
                    new_avg_cost = (
                        existing.shares * existing.avg_cost_raw + total_cost_raw
                    ) / new_shares
                    holdings[ev.symbol] = HoldingPosition(
                        symbol=ev.symbol,
                        shares=new_shares,
                        avg_cost_raw=new_avg_cost,
                        currency=existing.currency,
                        track=existing.track,
                    )
                else:
                    holdings[ev.symbol] = HoldingPosition(
                        symbol=ev.symbol,
                        shares=approved_qty,
                        avg_cost_raw=total_cost_raw / approved_qty,
                        currency=ev.currency,
                        track=ev.track,
                    )


                if ev.track == "MAIN_T1":
                    daily_main_net_flow_cny += total_cost_raw * fx
                elif ev.track == "BASKET_T2":
                    daily_basket_net_flow_cny += total_cost_raw * fx


                exec_ev = (
                    ev
                    if (approved_qty == ev.quantity and eff_fee_raw == ev.fee)
                    else replace(ev, quantity=approved_qty, gross_amount=gross_raw, fee=eff_fee_raw)
                )
                executed_events.append(exec_ev)
                continue


        # Optional EOD basket weight rebalance band (prevents cash/ETF weight drift)
        if active_policy.basket_rebalance_band is not None and active_policy.basket_proxy_symbol:
            target_w = max(_ZERO, min(_ONE, active_policy.basket_proxy_weight))
            unit_val = _proxy_unit_value_cny(dt, active_policy, market)
            if unit_val is not None and unit_val > _ZERO and _ZERO < target_w < _ONE:
                proxy_mv = basket_proxy_units * unit_val
                total_liq = basket_cash_cny + proxy_mv
                if total_liq > _ZERO and basket_cash_cny >= _ZERO:
                    actual_w = proxy_mv / total_liq
                    if abs(actual_w - target_w) > active_policy.basket_rebalance_band:
                        desired_proxy_mv = total_liq * target_w
                        trade_cny = desired_proxy_mv - proxy_mv
                        fric = _proxy_trade_friction_rate(active_policy)
                        if trade_cny > _ZERO:
                            spend = min(basket_cash_cny, trade_cny)
                            basket_cash_cny -= spend
                            basket_proxy_units += (spend * (_ONE - fric)) / unit_val
                        else:
                            sell_mv = min(proxy_mv, -trade_cny)
                            basket_proxy_units -= sell_mv / unit_val
                            if basket_proxy_units < Decimal("1e-12"):
                                basket_proxy_units = _ZERO
                            basket_cash_cny += sell_mv * (_ONE - fric)
                        interventions.append(
                            RuleInterventionLog(
                                snap_date=dt,
                                branch_id=fork.fork_id,
                                event_id=f"rebal_{dt.isoformat()}",
                                rule_code="BASKET_REBALANCE",
                                action_taken="REBALANCE",
                                symbol=active_policy.basket_proxy_symbol,
                                amount_cny=abs(trade_cny),
                                detail=(
                                    f"Rebalanced basket proxy weight from {actual_w:.4f} to {target_w:.4f} "
                                    f"(band=±{active_policy.basket_rebalance_band})"
                                ),
                            )
                        )


        # End-of-day mark-to-market valuation using raw prices & daily FX
        (
            main_equity_cny,
            basket_equity_cny,
            living_equity_cny,
            vc_equity_cny,
            mv_by_symbol,
        ) = _compute_holdings_valuation(dt, holdings, market)


        free_cash_cny, overdraft_liab_cny = _split_cash_and_overdraft_cny(dt, cash, market)
        liabilities_cny = _compute_cash_or_liab_cny(dt, liabilities, market) + overdraft_liab_cny
        living_total_cny = living_pool_cny + living_equity_cny
        basket_total_cny = _basket_liquid_value_cny(dt, active_policy) + basket_equity_cny


        nav_cny = (
            living_total_cny
            + basket_total_cny
            + free_cash_cny
            + main_equity_cny
            + vc_equity_cny
            - liabilities_cny
        )


        # Basket high-water mark & drawdown (cashflow-adjusted TWR drawdown)
        if basket_total_cny > basket_high_water_cny:
            basket_high_water_cny = basket_total_cny
        basket_ret = _compute_twr_return(basket_total_cny, prev_basket_total, daily_basket_net_flow_cny)
        basket_twr_index = basket_twr_index * (_ONE + basket_ret)
        if basket_twr_index > basket_twr_peak:
            basket_twr_peak = basket_twr_index
        basket_twr_dd = (
            (basket_twr_index / basket_twr_peak - _ONE)
            if basket_twr_peak > _ZERO
            else _ZERO
        )
        basket_drawdown_pct = basket_twr_dd


        # Portfolio daily TWR & TWR drawdown
        daily_ret = _compute_twr_return(nav_cny, prev_nav, daily_net_external_flow_cny)
        twr_index = twr_index * (_ONE + daily_ret)
        if twr_index > twr_peak:
            twr_peak = twr_index
        twr_drawdown_pct = (twr_index / twr_peak - _ONE) if twr_peak > _ZERO else _ZERO


        # Main-sleeve TWR & drawdown (unpolluted by profit-taking/additions/dividends)
        main_ret = _compute_twr_return(main_equity_cny, prev_main_equity, daily_main_net_flow_cny)
        main_twr_index = main_twr_index * (_ONE + main_ret)
        if main_twr_index > main_twr_peak:
            main_twr_peak = main_twr_index
        main_drawdown_pct = (
            (main_twr_index / main_twr_peak - _ONE) if main_twr_peak > _ZERO else _ZERO
        )


        # Dry powder ratio & max single stock concentration (uses active_policy & non-negative free_cash_cny)
        if nav_cny > _ZERO:
            excess_basket = max(_ZERO, basket_total_cny - active_policy.basket_floor_cny)
            dry_powder_ratio = (free_cash_cny + excess_basket) / nav_cny
            max_single_weight = max(
                (mv / nav_cny for mv in mv_by_symbol.values()),
                default=_ZERO,
            )
        else:
            dry_powder_ratio = _ZERO
            max_single_weight = _ZERO


        # Daily alerts (STRICTLY alert-only, never triggers sells)
        eod_view = LedgerStateView(
            branch_id=fork.fork_id,
            snap_date=dt,
            nav_cny=nav_cny,
            living_pool_cny=living_total_cny,
            basket_cny=basket_total_cny,
            basket_high_water_cny=basket_high_water_cny,
            main_equity_cny=main_equity_cny,
            free_cash_cny=free_cash_cny,
            main_drawdown_pct=main_drawdown_pct,
            basket_drawdown_pct=basket_drawdown_pct,
            max_single_weight=max_single_weight,
        )
        alerts = evaluate_daily_alerts(eod_view, active_policy)


        snapshots.append(
            ReplaySnapshot(
                branch_id=fork.fork_id,
                snap_date=dt,
                nav_cny=nav_cny,
                living_pool_cny=living_total_cny,
                basket_cny=basket_total_cny,
                basket_high_water_cny=basket_high_water_cny,
                main_equity_cny=main_equity_cny,
                free_cash_cny=free_cash_cny,
                liabilities_cny=liabilities_cny,
                net_external_flow_cny=daily_net_external_flow_cny,
                twr_index=twr_index,
                twr_drawdown_pct=twr_drawdown_pct,
                main_drawdown_pct=main_drawdown_pct,
                dry_powder_ratio=dry_powder_ratio,
                max_single_weight=max_single_weight,
                alerts_triggered=alerts,
            )
        )


        prev_nav = nav_cny
        prev_main_equity = main_equity_cny
        prev_basket_total = basket_total_cny
        prev_dt = dt


    return BranchResult(
        branch_id=fork.fork_id,
        name=fork.name,
        description=fork.description,
        snapshots=snapshots,
        executed_events=executed_events,
        interventions=interventions,
        final_holdings=holdings,
        cumulative_net_deposits_cny=cumulative_net_deposits_cny,
    )




def infer_missing_deposits(
    base_events: list[TransactionEvent],
    corporate_actions: list[TransactionEvent],
    opening: OpeningState,
    market: MarketData,
    *,
    policy: Optional[RulePolicy] = None,
    end_date: Optional[date] = None,
    preserve_basket_floor: bool = True,
) -> list[TransactionEvent]:
    """Derive a unified list of inferred DEPOSIT events from a baseline auto-deposit replay.

    When ``preserve_basket_floor=True`` (default), inference keeps ``opening.basket_cash_cny``
    ring-fenced so missing external deposits for the stock sleeve are inferred without draining
    the defensive reservoir. Feed the returned deposits into ALL branches with
    ``allow_negative_cash_auto_deposit=False`` for strictly apples-to-apples comparisons.
    """
    base_pol = replace(
        policy
        or RulePolicy(
            policy_id="infer_deposits",
            name="Infer Deposits",
            basket_ratchet_enabled=False,
            enforce_basket_floor_on_buy=False,
        ),
        allow_negative_cash_auto_deposit=True,
        basket_ratchet_enabled=False,
        enforce_basket_floor_on_buy=False,
    )
    infer_opening = (
        replace(opening, basket_cash_cny=_ZERO)
        if preserve_basket_floor
        else opening
    )
    inferred: list[TransactionEvent] = []
    replay_branch(
        base_events=base_events,
        corporate_actions=corporate_actions,
        opening=infer_opening,
        market=market,
        fork=DecisionFork(
            fork_id="__infer_deposits__",
            name="Infer Deposits",
            description="",
            fork_date=opening.as_of,
            policy=base_pol,
        ),
        end_date=end_date,
        auto_deposit_log=inferred,
    )
    return inferred


def run_forks(
    base_events: list[TransactionEvent],
    corporate_actions: list[TransactionEvent],
    opening: OpeningState,
    market: MarketData,
    forks: list[DecisionFork],
    end_date: Optional[date] = None,
) -> dict[str, BranchResult]:
    """Execute multiple counterfactual forks independently without state pollution."""
    results: dict[str, BranchResult] = {}
    ref_snaps: Optional[dict[date, ReplaySnapshot]] = None

    has_proportional = any(f.policy.buy_scaling_mode == "proportional" for f in forks)
    if has_proportional:
        main_fork = next((f for f in forks if f.fork_id == "main"), None)
        if main_fork is None:
            main_fork = next((f for f in forks if f.policy.buy_scaling_mode != "proportional"), None)
        if main_fork is not None:
            main_res = replay_branch(
                base_events=base_events,
                corporate_actions=corporate_actions,
                opening=opening,
                market=market,
                fork=main_fork,
                end_date=end_date,
            )
            results[main_fork.fork_id] = main_res
            ref_snaps = {s.snap_date: s for s in main_res.snapshots}

    for fork in forks:
        if fork.fork_id in results:
            continue
        results[fork.fork_id] = replay_branch(
            base_events=base_events,
            corporate_actions=corporate_actions,
            opening=opening,
            market=market,
            fork=fork,
            end_date=end_date,
            reference_snapshots=ref_snaps if fork.policy.buy_scaling_mode == "proportional" else None,
        )
    return results
