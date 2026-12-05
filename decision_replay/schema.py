"""Frozen data contract (M0) for decision-replay.

Shared single source of truth across:
- M1 (Notion Portfolio Ledger exporter & reconciler)
- M2 (Historical raw prices, FX, and corporate actions cache)
- M3 (Event-driven portfolio ledger & counterfactual fork engine)
- M4 (Pain/C-ledger metrics & interactive Plotly HTML report generator)
- M5 (Assembly, verification, and real-portfolio counterfactual reports)

Standard-library only so every module can import without heavy dependencies.
All monetary amounts, quantities, prices, and rates use Decimal.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
import json
from pathlib import Path
from typing import Any, Literal, Optional

SCHEMA_VERSION = "1.1.0"

Currency = Literal["CNY", "HKD", "USD"]
Track = Literal["LIVING_POOL", "BASKET_T2", "MAIN_T1", "VC_T3"]
EventType = Literal[
    "BUY",
    "SELL",
    "DEPOSIT",
    "WITHDRAW",
    "CASH_DIVIDEND",
    "STOCK_SPLIT",
    "IN_SPECIE_DISTRIBUTION",
    "DEBT_BORROW",
    "DEBT_REPAY",
]


def to_decimal(value: Any, default: str = "0") -> Decimal:
    if value is None or value == "":
        return Decimal(default)
    if isinstance(value, Decimal):
        return value
    return Decimal(str(value))


def to_date(value: Any) -> date:
    if isinstance(value, date):
        return value
    s = str(value).strip()
    return date.fromisoformat(s[:10])


@dataclass(frozen=True)
class HoldingPosition:
    symbol: str
    shares: Decimal
    avg_cost_raw: Decimal
    currency: Currency
    track: Track = "MAIN_T1"

    def to_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "shares": str(self.shares),
            "avg_cost_raw": str(self.avg_cost_raw),
            "currency": self.currency,
            "track": self.track,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "HoldingPosition":
        return cls(
            symbol=d["symbol"],
            shares=to_decimal(d["shares"]),
            avg_cost_raw=to_decimal(d.get("avg_cost_raw", "0")),
            currency=d["currency"],
            track=d.get("track", "MAIN_T1"),
        )


@dataclass(frozen=True)
class TransactionEvent:
    event_id: str
    trade_date: date
    event_type: EventType
    symbol: Optional[str] = None
    ticker_raw: str = ""
    track: Track = "MAIN_T1"
    quantity: Decimal = Decimal("0")
    price: Decimal = Decimal("0")
    currency: Currency = "HKD"
    fee: Decimal = Decimal("0")
    gross_amount: Optional[Decimal] = None
    fx_to_cny: Optional[Decimal] = None
    discipline_tag: Optional[str] = None
    sell_reason_cat: Optional[str] = None
    is_t_trade_sandbox: bool = False
    belief_refs: tuple[str, ...] = ()
    note: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "trade_date": self.trade_date.isoformat(),
            "event_type": self.event_type,
            "symbol": self.symbol,
            "ticker_raw": self.ticker_raw,
            "track": self.track,
            "quantity": str(self.quantity),
            "price": str(self.price),
            "currency": self.currency,
            "fee": str(self.fee),
            "gross_amount": None if self.gross_amount is None else str(self.gross_amount),
            "fx_to_cny": None if self.fx_to_cny is None else str(self.fx_to_cny),
            "discipline_tag": self.discipline_tag,
            "sell_reason_cat": self.sell_reason_cat,
            "is_t_trade_sandbox": self.is_t_trade_sandbox,
            "belief_refs": list(self.belief_refs),
            "note": self.note,
            "extra": self.extra,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "TransactionEvent":
        return cls(
            event_id=str(d["event_id"]),
            trade_date=to_date(d["trade_date"]),
            event_type=d["event_type"],
            symbol=d.get("symbol"),
            ticker_raw=d.get("ticker_raw", ""),
            track=d.get("track", "MAIN_T1"),
            quantity=to_decimal(d.get("quantity", "0")),
            price=to_decimal(d.get("price", "0")),
            currency=d.get("currency", "HKD"),
            fee=to_decimal(d.get("fee", "0")),
            gross_amount=None if d.get("gross_amount") is None else to_decimal(d["gross_amount"]),
            fx_to_cny=None if d.get("fx_to_cny") is None else to_decimal(d["fx_to_cny"]),
            discipline_tag=d.get("discipline_tag"),
            sell_reason_cat=d.get("sell_reason_cat"),
            is_t_trade_sandbox=bool(d.get("is_t_trade_sandbox", False)),
            belief_refs=tuple(d.get("belief_refs") or ()),
            note=d.get("note", ""),
            extra=dict(d.get("extra") or {}),
        )


@dataclass(frozen=True)
class PricePoint:
    trade_date: date
    symbol: str
    close_raw: Decimal
    currency: Currency
    adj_factor: Decimal = Decimal("1")

    def to_dict(self) -> dict[str, Any]:
        return {
            "trade_date": self.trade_date.isoformat(),
            "symbol": self.symbol,
            "close_raw": str(self.close_raw),
            "currency": self.currency,
            "adj_factor": str(self.adj_factor),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "PricePoint":
        return cls(
            trade_date=to_date(d["trade_date"]),
            symbol=d["symbol"],
            close_raw=to_decimal(d["close_raw"]),
            currency=d["currency"],
            adj_factor=to_decimal(d.get("adj_factor", "1"), default="1"),
        )


@dataclass(frozen=True)
class FxPoint:
    trade_date: date
    pair: str  # e.g. "HKD_CNY", "USD_CNY"
    rate: Decimal

    def to_dict(self) -> dict[str, Any]:
        return {
            "trade_date": self.trade_date.isoformat(),
            "pair": self.pair,
            "rate": str(self.rate),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "FxPoint":
        return cls(
            trade_date=to_date(d["trade_date"]),
            pair=d["pair"],
            rate=to_decimal(d["rate"]),
        )


@dataclass
class OpeningState:
    as_of: date
    cash: dict[Currency, Decimal] = field(
        default_factory=lambda: {"CNY": Decimal("0"), "HKD": Decimal("0"), "USD": Decimal("0")}
    )
    liabilities: dict[Currency, Decimal] = field(
        default_factory=lambda: {"CNY": Decimal("0"), "HKD": Decimal("0"), "USD": Decimal("0")}
    )
    holdings: dict[str, HoldingPosition] = field(default_factory=dict)
    living_pool_cny: Decimal = Decimal("0")
    basket_cash_cny: Decimal = Decimal("0")
    sleeve_mode: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "as_of": self.as_of.isoformat(),
            "cash": {k: str(v) for k, v in self.cash.items()},
            "liabilities": {k: str(v) for k, v in self.liabilities.items()},
            "holdings": {k: v.to_dict() for k, v in self.holdings.items()},
            "living_pool_cny": str(self.living_pool_cny),
            "basket_cash_cny": str(self.basket_cash_cny),
            "sleeve_mode": self.sleeve_mode,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "OpeningState":
        cash: dict[Currency, Decimal] = {"CNY": Decimal("0"), "HKD": Decimal("0"), "USD": Decimal("0")}
        for k, v in (d.get("cash") or {}).items():
            cash[k] = to_decimal(v)
        liabilities: dict[Currency, Decimal] = {"CNY": Decimal("0"), "HKD": Decimal("0"), "USD": Decimal("0")}
        for k, v in (d.get("liabilities") or {}).items():
            liabilities[k] = to_decimal(v)
        holdings = {k: HoldingPosition.from_dict(v) for k, v in (d.get("holdings") or {}).items()}
        return cls(
            as_of=to_date(d["as_of"]),
            cash=cash,
            liabilities=liabilities,
            holdings=holdings,
            living_pool_cny=to_decimal(d.get("living_pool_cny", "0")),
            basket_cash_cny=to_decimal(d.get("basket_cash_cny", "0")),
            sleeve_mode=bool(d.get("sleeve_mode", False)),
        )


@dataclass
class RulePolicy:
    policy_id: str
    name: str
    living_pool_floor_cny: Decimal = Decimal("1200000")
    basket_floor_cny: Decimal = Decimal("2000000")
    basket_ratchet_enabled: bool = False
    enforce_basket_floor_on_buy: bool = False
    deep_bear_reflow_dd: Decimal = Decimal("-0.35")
    main_dd_review_alert: Decimal = Decimal("-0.40")
    basket_dd_review_alert: Decimal = Decimal("-0.15")
    living_pool_dd_alert: Decimal = Decimal("-0.005")
    forbid_high_val_horizontal_swap: bool = False
    swap_window_days: int = 14
    max_single_stock_warn: Decimal = Decimal("0.85")
    exclude_t_trade_sandbox: bool = False
    allow_negative_cash_auto_deposit: bool = True
    basket_proxy_symbol: Optional[str] = None
    basket_proxy_currency: Currency = "CNY"
    basket_proxy_weight: Decimal = Decimal("1")
    basket_cash_annual_yield: Decimal = Decimal("0")
    basket_ratchet_inflow_ratio: Decimal = Decimal("1")
    basket_ratchet_cap_nav_pct: Optional[Decimal] = None
    basket_ratchet_cap_cny: Optional[Decimal] = None
    basket_rebalance_band: Optional[Decimal] = None
    default_hk_fee_bps: Decimal = Decimal("0")
    default_cn_fee_bps: Decimal = Decimal("0")
    default_us_fee_bps: Decimal = Decimal("0")
    fx_spread_bps: Decimal = Decimal("0")
    basket_proxy_fee_bps: Decimal = Decimal("0")
    basket_proxy_annual_drag: Decimal = Decimal("0")
    debt_annual_interest_rate: Decimal = Decimal("0")
    buy_scaling_mode: Literal["truncate", "proportional"] = "truncate"

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_id": self.policy_id,
            "name": self.name,
            "living_pool_floor_cny": str(self.living_pool_floor_cny),
            "basket_floor_cny": str(self.basket_floor_cny),
            "basket_ratchet_enabled": self.basket_ratchet_enabled,
            "enforce_basket_floor_on_buy": self.enforce_basket_floor_on_buy,
            "deep_bear_reflow_dd": str(self.deep_bear_reflow_dd),
            "main_dd_review_alert": str(self.main_dd_review_alert),
            "basket_dd_review_alert": str(self.basket_dd_review_alert),
            "living_pool_dd_alert": str(self.living_pool_dd_alert),
            "forbid_high_val_horizontal_swap": self.forbid_high_val_horizontal_swap,
            "swap_window_days": self.swap_window_days,
            "max_single_stock_warn": str(self.max_single_stock_warn),
            "exclude_t_trade_sandbox": self.exclude_t_trade_sandbox,
            "allow_negative_cash_auto_deposit": self.allow_negative_cash_auto_deposit,
            "basket_proxy_symbol": self.basket_proxy_symbol,
            "basket_proxy_currency": self.basket_proxy_currency,
            "basket_proxy_weight": str(self.basket_proxy_weight),
            "basket_cash_annual_yield": str(self.basket_cash_annual_yield),
            "basket_ratchet_inflow_ratio": str(self.basket_ratchet_inflow_ratio),
            "basket_ratchet_cap_nav_pct": str(self.basket_ratchet_cap_nav_pct) if self.basket_ratchet_cap_nav_pct is not None else None,
            "basket_ratchet_cap_cny": str(self.basket_ratchet_cap_cny) if self.basket_ratchet_cap_cny is not None else None,
            "basket_rebalance_band": str(self.basket_rebalance_band) if self.basket_rebalance_band is not None else None,
            "default_hk_fee_bps": str(self.default_hk_fee_bps),
            "default_cn_fee_bps": str(self.default_cn_fee_bps),
            "default_us_fee_bps": str(self.default_us_fee_bps),
            "fx_spread_bps": str(self.fx_spread_bps),
            "basket_proxy_fee_bps": str(self.basket_proxy_fee_bps),
            "basket_proxy_annual_drag": str(self.basket_proxy_annual_drag),
            "debt_annual_interest_rate": str(self.debt_annual_interest_rate),
            "buy_scaling_mode": self.buy_scaling_mode,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "RulePolicy":
        return cls(
            policy_id=d["policy_id"],
            name=d["name"],
            living_pool_floor_cny=to_decimal(d.get("living_pool_floor_cny", "1200000")),
            basket_floor_cny=to_decimal(d.get("basket_floor_cny", "2000000")),
            basket_ratchet_enabled=bool(d.get("basket_ratchet_enabled", False)),
            enforce_basket_floor_on_buy=bool(d.get("enforce_basket_floor_on_buy", False)),
            deep_bear_reflow_dd=to_decimal(d.get("deep_bear_reflow_dd", "-0.35")),
            main_dd_review_alert=to_decimal(d.get("main_dd_review_alert", "-0.40")),
            basket_dd_review_alert=to_decimal(d.get("basket_dd_review_alert", "-0.15")),
            living_pool_dd_alert=to_decimal(d.get("living_pool_dd_alert", "-0.005")),
            forbid_high_val_horizontal_swap=bool(d.get("forbid_high_val_horizontal_swap", False)),
            swap_window_days=int(d.get("swap_window_days", 14)),
            max_single_stock_warn=to_decimal(d.get("max_single_stock_warn", "0.85")),
            exclude_t_trade_sandbox=bool(d.get("exclude_t_trade_sandbox", False)),
            allow_negative_cash_auto_deposit=bool(d.get("allow_negative_cash_auto_deposit", True)),
            basket_proxy_symbol=d.get("basket_proxy_symbol"),
            basket_proxy_currency=d.get("basket_proxy_currency", "CNY"),
            basket_proxy_weight=to_decimal(d.get("basket_proxy_weight", "1"), default="1"),
            basket_cash_annual_yield=to_decimal(d.get("basket_cash_annual_yield", "0")),
            basket_ratchet_inflow_ratio=to_decimal(d.get("basket_ratchet_inflow_ratio", "1"), default="1"),
            basket_ratchet_cap_nav_pct=to_decimal(d["basket_ratchet_cap_nav_pct"]) if d.get("basket_ratchet_cap_nav_pct") is not None else None,
            basket_ratchet_cap_cny=to_decimal(d["basket_ratchet_cap_cny"]) if d.get("basket_ratchet_cap_cny") is not None else None,
            basket_rebalance_band=to_decimal(d["basket_rebalance_band"]) if d.get("basket_rebalance_band") is not None else None,
            default_hk_fee_bps=to_decimal(d.get("default_hk_fee_bps", "0")),
            default_cn_fee_bps=to_decimal(d.get("default_cn_fee_bps", "0")),
            default_us_fee_bps=to_decimal(d.get("default_us_fee_bps", "0")),
            fx_spread_bps=to_decimal(d.get("fx_spread_bps", "0")),
            basket_proxy_fee_bps=to_decimal(d.get("basket_proxy_fee_bps", "0")),
            basket_proxy_annual_drag=to_decimal(d.get("basket_proxy_annual_drag", "0")),
            debt_annual_interest_rate=to_decimal(d.get("debt_annual_interest_rate", "0")),
            buy_scaling_mode=d.get("buy_scaling_mode", "truncate"),
        )


@dataclass(frozen=True)
class DecisionFork:
    fork_id: str
    name: str
    description: str
    fork_date: date
    policy: RulePolicy
    parent_branch: str = "main"
    skip_event_ids: tuple[str, ...] = ()
    skip_predicates: tuple[dict[str, Any], ...] = ()
    overrides: tuple[TransactionEvent, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "fork_id": self.fork_id,
            "name": self.name,
            "description": self.description,
            "fork_date": self.fork_date.isoformat(),
            "policy": self.policy.to_dict(),
            "parent_branch": self.parent_branch,
            "skip_event_ids": list(self.skip_event_ids),
            "skip_predicates": list(self.skip_predicates),
            "overrides": [e.to_dict() for e in self.overrides],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "DecisionFork":
        return cls(
            fork_id=d["fork_id"],
            name=d["name"],
            description=d.get("description", ""),
            fork_date=to_date(d["fork_date"]),
            policy=RulePolicy.from_dict(d["policy"]),
            parent_branch=d.get("parent_branch", "main"),
            skip_event_ids=tuple(d.get("skip_event_ids") or ()),
            skip_predicates=tuple(d.get("skip_predicates") or ()),
            overrides=tuple(TransactionEvent.from_dict(e) for e in (d.get("overrides") or ())),
        )


@dataclass(frozen=True)
class ReplaySnapshot:
    branch_id: str
    snap_date: date
    nav_cny: Decimal
    living_pool_cny: Decimal
    basket_cny: Decimal
    basket_high_water_cny: Decimal
    main_equity_cny: Decimal
    free_cash_cny: Decimal
    liabilities_cny: Decimal
    net_external_flow_cny: Decimal
    twr_index: Decimal
    twr_drawdown_pct: Decimal
    main_drawdown_pct: Decimal
    dry_powder_ratio: Decimal
    max_single_weight: Decimal
    alerts_triggered: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "branch_id": self.branch_id,
            "snap_date": self.snap_date.isoformat(),
            "nav_cny": str(self.nav_cny),
            "living_pool_cny": str(self.living_pool_cny),
            "basket_cny": str(self.basket_cny),
            "basket_high_water_cny": str(self.basket_high_water_cny),
            "main_equity_cny": str(self.main_equity_cny),
            "free_cash_cny": str(self.free_cash_cny),
            "liabilities_cny": str(self.liabilities_cny),
            "net_external_flow_cny": str(self.net_external_flow_cny),
            "twr_index": str(self.twr_index),
            "twr_drawdown_pct": str(self.twr_drawdown_pct),
            "main_drawdown_pct": str(self.main_drawdown_pct),
            "dry_powder_ratio": str(self.dry_powder_ratio),
            "max_single_weight": str(self.max_single_weight),
            "alerts_triggered": list(self.alerts_triggered),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ReplaySnapshot":
        return cls(
            branch_id=d["branch_id"],
            snap_date=to_date(d["snap_date"]),
            nav_cny=to_decimal(d["nav_cny"]),
            living_pool_cny=to_decimal(d["living_pool_cny"]),
            basket_cny=to_decimal(d["basket_cny"]),
            basket_high_water_cny=to_decimal(d["basket_high_water_cny"]),
            main_equity_cny=to_decimal(d["main_equity_cny"]),
            free_cash_cny=to_decimal(d["free_cash_cny"]),
            liabilities_cny=to_decimal(d["liabilities_cny"]),
            net_external_flow_cny=to_decimal(d["net_external_flow_cny"]),
            twr_index=to_decimal(d["twr_index"]),
            twr_drawdown_pct=to_decimal(d["twr_drawdown_pct"]),
            main_drawdown_pct=to_decimal(d["main_drawdown_pct"]),
            dry_powder_ratio=to_decimal(d["dry_powder_ratio"]),
            max_single_weight=to_decimal(d["max_single_weight"]),
            alerts_triggered=tuple(d.get("alerts_triggered") or ()),
        )


@dataclass(frozen=True)
class RuleInterventionLog:
    snap_date: date
    branch_id: str
    event_id: str
    rule_code: str
    action_taken: str
    symbol: Optional[str]
    amount_cny: Decimal
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "snap_date": self.snap_date.isoformat(),
            "branch_id": self.branch_id,
            "event_id": self.event_id,
            "rule_code": self.rule_code,
            "action_taken": self.action_taken,
            "symbol": self.symbol,
            "amount_cny": str(self.amount_cny),
            "detail": self.detail,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "RuleInterventionLog":
        return cls(
            snap_date=to_date(d["snap_date"]),
            branch_id=d["branch_id"],
            event_id=d["event_id"],
            rule_code=d["rule_code"],
            action_taken=d["action_taken"],
            symbol=d.get("symbol"),
            amount_cny=to_decimal(d["amount_cny"]),
            detail=d.get("detail", ""),
        )


@dataclass
class BranchResult:
    branch_id: str
    name: str
    description: str
    snapshots: list[ReplaySnapshot]
    executed_events: list[TransactionEvent]
    interventions: list[RuleInterventionLog]
    final_holdings: dict[str, HoldingPosition]
    cumulative_net_deposits_cny: Decimal = Decimal("0")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "branch_id": self.branch_id,
            "name": self.name,
            "description": self.description,
            "cumulative_net_deposits_cny": str(self.cumulative_net_deposits_cny),
            "snapshots": [s.to_dict() for s in self.snapshots],
            "executed_events": [e.to_dict() for e in self.executed_events],
            "interventions": [i.to_dict() for i in self.interventions],
            "final_holdings": {k: v.to_dict() for k, v in self.final_holdings.items()},
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "BranchResult":
        return cls(
            branch_id=d["branch_id"],
            name=d["name"],
            description=d.get("description", ""),
            snapshots=[ReplaySnapshot.from_dict(s) for s in d.get("snapshots", [])],
            executed_events=[TransactionEvent.from_dict(e) for e in d.get("executed_events", [])],
            interventions=[RuleInterventionLog.from_dict(i) for i in d.get("interventions", [])],
            final_holdings={k: HoldingPosition.from_dict(v) for k, v in (d.get("final_holdings") or {}).items()},
            cumulative_net_deposits_cny=to_decimal(d.get("cumulative_net_deposits_cny", "0")),
        )


@dataclass(frozen=True)
class CLedgerRow:
    event_id: str
    sell_date: date
    eval_date: date
    symbol: str
    quantity: Decimal
    sell_price_raw: Decimal
    eval_price_raw: Decimal
    currency: Currency
    sell_reason_cat: str
    # Positive = selling saved money vs holding 365d; negative = sold too early (missed upside)
    net_effect_cny: Decimal
    price_change_pct: Decimal
    horizon_days: int
    is_partial_horizon: bool = False
    eval_price_adj: Optional[Decimal] = None
    sell_fx: Optional[Decimal] = None
    eval_fx: Optional[Decimal] = None
    sell_value_cny: Optional[Decimal] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "sell_date": self.sell_date.isoformat(),
            "eval_date": self.eval_date.isoformat(),
            "symbol": self.symbol,
            "quantity": str(self.quantity),
            "sell_price_raw": str(self.sell_price_raw),
            "eval_price_raw": str(self.eval_price_raw),
            "eval_price_adj": None if self.eval_price_adj is None else str(self.eval_price_adj),
            "currency": self.currency,
            "sell_fx": None if self.sell_fx is None else str(self.sell_fx),
            "eval_fx": None if self.eval_fx is None else str(self.eval_fx),
            "sell_value_cny": None if self.sell_value_cny is None else str(self.sell_value_cny),
            "sell_reason_cat": self.sell_reason_cat,
            "net_effect_cny": str(self.net_effect_cny),
            "price_change_pct": str(self.price_change_pct),
            "horizon_days": self.horizon_days,
            "is_partial_horizon": self.is_partial_horizon,
        }


@dataclass(frozen=True)
class BranchMetrics:
    branch_id: str
    name: str
    start_date: date
    end_date: date
    final_nav_cny: Decimal
    net_profit_cny: Decimal
    total_twr_return: Decimal
    cagr_twr: Decimal
    max_drawdown_twr: Decimal
    ulcer_index: Decimal
    martin_ratio: Decimal
    max_underwater_days: int
    avg_dry_powder_during_dd30: Optional[Decimal]
    min_dry_powder_during_dd30: Optional[Decimal]
    living_pool_breach_days: int
    basket_floor_breach_days: int
    alert_counts: dict[str, int]
    intervention_count: int
    c_ledger_net_effect_cny: Decimal
    c_ledger_rows: tuple[CLedgerRow, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "branch_id": self.branch_id,
            "name": self.name,
            "start_date": self.start_date.isoformat(),
            "end_date": self.end_date.isoformat(),
            "final_nav_cny": str(self.final_nav_cny),
            "net_profit_cny": str(self.net_profit_cny),
            "total_twr_return": str(self.total_twr_return),
            "cagr_twr": str(self.cagr_twr),
            "max_drawdown_twr": str(self.max_drawdown_twr),
            "ulcer_index": str(self.ulcer_index),
            "martin_ratio": str(self.martin_ratio),
            "max_underwater_days": self.max_underwater_days,
            "avg_dry_powder_during_dd30": None if self.avg_dry_powder_during_dd30 is None else str(self.avg_dry_powder_during_dd30),
            "min_dry_powder_during_dd30": None if self.min_dry_powder_during_dd30 is None else str(self.min_dry_powder_during_dd30),
            "living_pool_breach_days": self.living_pool_breach_days,
            "basket_floor_breach_days": self.basket_floor_breach_days,
            "alert_counts": self.alert_counts,
            "intervention_count": self.intervention_count,
            "c_ledger_net_effect_cny": str(self.c_ledger_net_effect_cny),
            "c_ledger_rows": [r.to_dict() for r in self.c_ledger_rows],
        }


def save_json(path: str | Path, payload: Any) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))
