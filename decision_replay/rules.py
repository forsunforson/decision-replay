"""Rule policy & decision fork interceptors (M3) for decision-replay.


Pure standard-library implementation strictly reusing frozen M0 schema types.
All monetary amounts, quantities, prices, weights, and ratios use Decimal.
"""


from __future__ import annotations


from dataclasses import dataclass
from datetime import date
from decimal import Decimal, ROUND_DOWN
from typing import Any, Optional, Sequence


from decision_replay.schema import (
    Currency,
    DecisionFork,
    RuleInterventionLog,
    RulePolicy,
    Track,
    TransactionEvent,
    to_date,
    to_decimal,
)


_ZERO = Decimal("0")
_ONE = Decimal("1")
_TEN_THOUSAND = Decimal("10000")
_SENTINEL = object()


def effective_trade_fee_bps(ev: TransactionEvent, policy: RulePolicy) -> Decimal:
    """Return single-side default fee rate (in bps) when ev.fee == 0."""
    sym = (ev.symbol or "").upper()
    if sym.endswith(".HK") or ev.currency == "HKD":
        return max(_ZERO, policy.default_hk_fee_bps)
    if sym.endswith((".SS", ".SH", ".SZ")) or ev.currency == "CNY":
        return max(_ZERO, policy.default_cn_fee_bps)
    if ev.currency == "USD":
        return max(_ZERO, policy.default_us_fee_bps)
    return _ZERO


def effective_trade_fee_raw(ev: TransactionEvent, gross_raw: Decimal, policy: RulePolicy) -> Decimal:
    """Return explicit ev.fee if > 0, else default market bps applied to gross_raw."""
    if ev.fee > _ZERO:
        return ev.fee
    bps = effective_trade_fee_bps(ev, policy)
    if bps <= _ZERO or gross_raw <= _ZERO:
        return _ZERO
    return gross_raw * bps / _TEN_THOUSAND




@dataclass(frozen=True)
class LedgerStateView:
    """Read-only point-in-time ledger view passed to rule evaluators."""


    branch_id: str
    snap_date: date
    nav_cny: Decimal
    living_pool_cny: Decimal
    basket_cny: Decimal
    basket_high_water_cny: Decimal
    main_equity_cny: Decimal
    free_cash_cny: Decimal
    main_drawdown_pct: Decimal
    basket_drawdown_pct: Decimal
    max_single_weight: Decimal
    fx_to_cny: Decimal = _ONE




def _get_field(state_view: Any, name: str, default: Any = _ZERO) -> Any:
    """Read a field from either a LedgerStateView/dataclass or a mapping."""
    if isinstance(state_view, dict):
        return state_view.get(name, default)
    return getattr(state_view, name, default)




def _matches_value(actual: Any, expected: Any) -> bool:
    if isinstance(expected, (list, tuple, set, frozenset)):
        return actual in expected
    return actual == expected




def _matches_predicate(ev: TransactionEvent, predicate: dict[str, Any]) -> bool:
    """Evaluate a single skip_predicate dict (AND across all keys)."""
    if not predicate:
        return False


    for key, expected in predicate.items():
        if key == "start_date":
            if ev.trade_date < to_date(expected):
                return False
        elif key == "end_date":
            if ev.trade_date > to_date(expected):
                return False
        elif key in ("symbol", "event_type", "discipline_tag", "sell_reason_cat"):
            if not _matches_value(getattr(ev, key), expected):
                return False
        else:
            actual = getattr(ev, key, _SENTINEL)
            if actual is _SENTINEL or not _matches_value(actual, expected):
                return False


    return True




def should_skip_event(
    ev: TransactionEvent,
    fork: DecisionFork,
) -> tuple[bool, Optional[str]]:
    """Determine whether an event should be skipped under a DecisionFork.


    Only evaluates skip rules on or after ``fork.fork_date``:
    1. ``ev.event_id`` in ``fork.skip_event_ids`` -> ``(True, "FORK_SKIP_ID")``
    2. Matches any dict in ``fork.skip_predicates`` (AND within dict, OR across
       dicts) -> ``(True, "FORK_SKIP_PREDICATE")``
    3. ``fork.policy.exclude_t_trade_sandbox and ev.is_t_trade_sandbox`` ->
       ``(True, "EXCLUDE_T_SANDBOX")``
    """
    if ev.trade_date < fork.fork_date:
        return (False, None)


    if ev.event_id in fork.skip_event_ids:
        return (True, "FORK_SKIP_ID")


    for predicate in fork.skip_predicates:
        if _matches_predicate(ev, predicate):
            return (True, "FORK_SKIP_PREDICATE")


    if fork.policy.exclude_t_trade_sandbox and ev.is_t_trade_sandbox:
        return (True, "EXCLUDE_T_SANDBOX")


    return (False, None)




def _extract_sell_record(item: Any) -> tuple[Optional[date], Optional[str], Track]:
    """Normalize a recent_sells entry to ``(sell_date, symbol, track)``."""
    if isinstance(item, TransactionEvent):
        return (item.trade_date, item.symbol, item.track)
    if isinstance(item, dict):
        dt_raw = item.get("trade_date") or item.get("sell_date")
        dt = to_date(dt_raw) if dt_raw is not None else None
        return (dt, item.get("symbol"), item.get("track", "MAIN_T1"))
    if isinstance(item, (tuple, list)):
        if len(item) == 2:
            return (to_date(item[0]), item[1], "MAIN_T1")
        if len(item) >= 3:
            return (to_date(item[0]), item[1], item[2])
    return (None, None, "MAIN_T1")




def evaluate_buy_interception(
    ev: TransactionEvent,
    state_view: Any,
    policy: RulePolicy,
    recent_sells: Sequence[Any],
) -> tuple[str, Decimal, list[RuleInterventionLog]]:
    """Evaluate pre-trade buy interceptors (BEL-011 & BEL-008).


    Returns:
        ``(action, approved_quantity, intervention_logs)`` where ``action`` is
        one of ``"EXECUTE"``, ``"TRUNCATE"``, ``"SKIP_TO_BASKET"``, or
        ``"SKIP_BASKET_FLOOR"``.
    """
    if ev.event_type != "BUY" or ev.quantity <= _ZERO:
        return ("EXECUTE", ev.quantity, [])


    branch_id = str(_get_field(state_view, "branch_id", ""))
    fx = (
        ev.fx_to_cny
        if ev.fx_to_cny is not None
        else to_decimal(_get_field(state_view, "fx_to_cny", _ONE), default="1")
    )
    gross_raw = ev.gross_amount if ev.gross_amount is not None else (ev.quantity * ev.price)
    eff_fee_raw = effective_trade_fee_raw(ev, gross_raw, policy)
    total_cost_cny = (gross_raw + eff_fee_raw) * fx


    # BEL-011: Forbid high-valuation horizontal swap within swap_window_days
    if policy.forbid_high_val_horizontal_swap and ev.track == "MAIN_T1" and ev.symbol:
        for record in recent_sells:
            sell_date, sell_symbol, sell_track = _extract_sell_record(record)
            if sell_date is None or sell_symbol is None:
                continue
            if sell_track != "MAIN_T1" or sell_symbol == ev.symbol:
                continue
            delta_days = (ev.trade_date - sell_date).days
            if 0 <= delta_days <= policy.swap_window_days:
                log = RuleInterventionLog(
                    snap_date=ev.trade_date,
                    branch_id=branch_id,
                    event_id=ev.event_id,
                    rule_code="BEL011_SWAP_BLOCKED",
                    action_taken="SKIP_TO_BASKET",
                    symbol=ev.symbol,
                    amount_cny=total_cost_cny,
                    detail=(
                        f"Blocked MAIN_T1 horizontal swap into {ev.symbol} "
                        f"within {delta_days}d of selling {sell_symbol} "
                        f"(window={policy.swap_window_days}d); funds kept in BASKET_T2/cash"
                    ),
                )
                return ("SKIP_TO_BASKET", _ZERO, [log])


    # BEL-008: Protect inviolable basket_floor_cny (2M floor NEVER breached).
    # - When basket_ratchet_enabled=True and NOT in deep bear: basket funds stay locked (0 draw).
    # - In deep bear (main_dd <= deep_bear_reflow_dd) or when ratchet disabled:
    #   ONLY excess ABOVE basket_floor_cny may reflow into MAIN_T1.
    if policy.enforce_basket_floor_on_buy and ev.track == "MAIN_T1":
        free_cash_cny = max(_ZERO, to_decimal(_get_field(state_view, "free_cash_cny", _ZERO)))
        basket_cny = to_decimal(_get_field(state_view, "basket_cny", _ZERO))
        main_dd = to_decimal(_get_field(state_view, "main_drawdown_pct", _ZERO))

        needed_from_basket_cny = max(_ZERO, total_cost_cny - free_cash_cny)
        if needed_from_basket_cny > _ZERO:
            in_deep_bear = main_dd <= policy.deep_bear_reflow_dd
            excess_basket_cny = max(_ZERO, basket_cny - policy.basket_floor_cny)
            if policy.basket_ratchet_enabled and not in_deep_bear:
                max_from_basket_cny = _ZERO
            else:
                max_from_basket_cny = excess_basket_cny

            if needed_from_basket_cny <= max_from_basket_cny:
                if policy.basket_ratchet_enabled and in_deep_bear:
                    log = RuleInterventionLog(
                        snap_date=ev.trade_date,
                        branch_id=branch_id,
                        event_id=ev.event_id,
                        rule_code="BEL008_DEEP_BEAR_REFLOW",
                        action_taken="ALLOW_EXCESS_REFLOW",
                        symbol=ev.symbol,
                        amount_cny=needed_from_basket_cny,
                        detail=(
                            f"Deep-bear excess basket reflow for {ev.symbol}: "
                            f"main_dd={main_dd} <= {policy.deep_bear_reflow_dd}, "
                            f"floor={policy.basket_floor_cny} preserved"
                        ),
                    )
                    return ("EXECUTE", ev.quantity, [log])
                return ("EXECUTE", ev.quantity, [])

            max_spendable_cny = free_cash_cny + max_from_basket_cny
            if ev.fee > _ZERO:
                fee_cny = ev.fee * fx
                unit_cost_cny = ev.price * fx
            else:
                fee_cny = _ZERO
                fee_rate = effective_trade_fee_bps(ev, policy) / _TEN_THOUSAND
                unit_cost_cny = ev.price * fx * (_ONE + fee_rate)

            if unit_cost_cny <= _ZERO or max_spendable_cny <= fee_cny:
                approved_qty = _ZERO
            else:
                approved_qty = ((max_spendable_cny - fee_cny) / unit_cost_cny).to_integral_value(
                    rounding=ROUND_DOWN
                )
                approved_qty = min(approved_qty, ev.quantity)

            if approved_qty <= _ZERO:
                log = RuleInterventionLog(
                    snap_date=ev.trade_date,
                    branch_id=branch_id,
                    event_id=ev.event_id,
                    rule_code="BEL008_BASKET_FLOOR_PROTECTED",
                    action_taken="SKIP",
                    symbol=ev.symbol,
                    amount_cny=total_cost_cny,
                    detail=(
                        f"Skipped buy of {ev.symbol} to protect basket floor "
                        f"{policy.basket_floor_cny} CNY (basket={basket_cny} CNY, "
                        f"allowed_draw={max_from_basket_cny}, main_dd={main_dd})"
                    ),
                )
                return ("SKIP_BASKET_FLOOR", _ZERO, [log])

            if approved_qty < ev.quantity:
                reduced_cny = (ev.quantity - approved_qty) * unit_cost_cny
                log = RuleInterventionLog(
                    snap_date=ev.trade_date,
                    branch_id=branch_id,
                    event_id=ev.event_id,
                    rule_code="BEL008_BASKET_FLOOR_PROTECTED",
                    action_taken="TRUNCATE",
                    symbol=ev.symbol,
                    amount_cny=reduced_cny,
                    detail=(
                        f"Truncated buy of {ev.symbol} from {ev.quantity} to {approved_qty} shares "
                        f"to protect basket floor {policy.basket_floor_cny} CNY"
                    ),
                )
                return ("TRUNCATE", approved_qty, [log])


    return ("EXECUTE", ev.quantity, [])




def evaluate_sell_routing(
    ev: TransactionEvent,
    proceeds_cny: Decimal,
    policy: RulePolicy,
    *,
    logs: Optional[list[RuleInterventionLog]] = None,
    branch_id: str = "",
) -> Track:
    """Route net sell proceeds to the target track under BEL-008 ratchet policy.


    When ``policy.basket_ratchet_enabled`` is True and ``ev`` is a ``MAIN_T1``
    sell with positive net proceeds, routes proceeds to ``BASKET_T2`` and
    appends ``RuleInterventionLog(rule_code="BEL008_RATCHET_INFLOW")`` if
    ``logs`` is supplied.
    """
    if (
        policy.basket_ratchet_enabled
        and ev.event_type == "SELL"
        and ev.track == "MAIN_T1"
        and proceeds_cny > _ZERO
    ):
        if logs is not None:
            logs.append(
                RuleInterventionLog(
                    snap_date=ev.trade_date,
                    branch_id=branch_id,
                    event_id=ev.event_id,
                    rule_code="BEL008_RATCHET_INFLOW",
                    action_taken="ROUTE_TO_BASKET",
                    symbol=ev.symbol,
                    amount_cny=proceeds_cny,
                    detail=(
                        f"Routed MAIN_T1 sell proceeds of {ev.symbol} "
                        f"({proceeds_cny} CNY) into BASKET_T2 ratchet"
                    ),
                )
            )
        return "BASKET_T2"


    return ev.track




def evaluate_daily_alerts(
    state_view: Any,
    policy: RulePolicy,
) -> tuple[str, ...]:
    """Evaluate daily risk & discipline alerts (STRICTLY ALERT-ONLY, never sells).


    Alerts checked:
    - ``MAIN_DD_40_FORCE_REVIEW``: ``main_drawdown_pct <= policy.main_dd_review_alert``
    - ``BASKET_DD_15_FORCE_REVIEW``: ``basket_drawdown_pct <= policy.basket_dd_review_alert``
    - ``LIVING_POOL_BREACH``: ``living_pool_cny < policy.living_pool_floor_cny``
    - ``BEL001_SINGLE_STOCK_OVER_85``: ``max_single_weight >= policy.max_single_stock_warn``
    """
    alerts: list[str] = []


    main_dd = to_decimal(_get_field(state_view, "main_drawdown_pct", _ZERO))
    basket_dd = to_decimal(_get_field(state_view, "basket_drawdown_pct", _ZERO))
    living_pool_cny = to_decimal(_get_field(state_view, "living_pool_cny", _ZERO))
    max_single_weight = to_decimal(_get_field(state_view, "max_single_weight", _ZERO))


    if main_dd <= policy.main_dd_review_alert:
        alerts.append("MAIN_DD_40_FORCE_REVIEW")


    if basket_dd <= policy.basket_dd_review_alert:
        alerts.append("BASKET_DD_15_FORCE_REVIEW")


    if living_pool_cny < policy.living_pool_floor_cny:
        alerts.append("LIVING_POOL_BREACH")


    if max_single_weight >= policy.max_single_stock_warn:
        alerts.append("BEL001_SINGLE_STOCK_OVER_85")


    return tuple(alerts)
