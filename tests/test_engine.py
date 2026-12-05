"""Comprehensive unit test suite for decision-replay Module M3 (rules & engine).


Uses standard-library unittest (also compatible with pytest).
All synthetic test cases verify exact Decimal accounting without external data.
"""


from __future__ import annotations


from datetime import date
from decimal import Decimal
import unittest


from decision_replay.engine import MarketData, infer_missing_deposits, replay_branch, run_forks
from decision_replay.rules import (
    LedgerStateView,
    evaluate_buy_interception,
    evaluate_daily_alerts,
    evaluate_sell_routing,
    should_skip_event,
)
from decision_replay.schema import (
    BranchResult,
    DecisionFork,
    FxPoint,
    HoldingPosition,
    OpeningState,
    PricePoint,
    RulePolicy,
    TransactionEvent,
)




def _baseline_policy(**overrides) -> RulePolicy:
    defaults = dict(
        policy_id="base",
        name="Baseline Policy",
        living_pool_floor_cny=Decimal("0"),
        basket_floor_cny=Decimal("2000000"),
        basket_ratchet_enabled=False,
        enforce_basket_floor_on_buy=False,
        forbid_high_val_horizontal_swap=False,
        exclude_t_trade_sandbox=False,
        allow_negative_cash_auto_deposit=True,
    )
    defaults.update(overrides)
    return RulePolicy(**defaults)




def _make_fork(
    fork_id: str = "main",
    fork_date: date = date(2024, 1, 1),
    policy: RulePolicy | None = None,
    **kwargs,
) -> DecisionFork:
    return DecisionFork(
        fork_id=fork_id,
        name=kwargs.pop("name", fork_id),
        description=kwargs.pop("description", ""),
        fork_date=fork_date,
        policy=policy or _baseline_policy(),
        **kwargs,
    )




class TestMarketData(unittest.TestCase):
    """MarketData forward-fill, CNY identity FX, and missing-data KeyError."""


    def test_01_market_data_forward_fill_and_errors(self) -> None:
        market = MarketData(
            prices=[
                PricePoint(date(2024, 1, 2), "0700.HK", Decimal("300"), "HKD"),
                PricePoint(date(2024, 1, 5), "0700.HK", Decimal("310"), "HKD"),
            ],
            fx_points=[
                FxPoint(date(2024, 1, 2), "HKD_CNY", Decimal("0.90")),
                FxPoint(date(2024, 1, 5), "HKD_CNY", Decimal("0.92")),
            ],
        )
        # Forward-fill on non-trading / gap day
        self.assertEqual(market.get_price_raw(date(2024, 1, 4), "0700.HK"), Decimal("300"))
        self.assertEqual(market.get_price_raw(date(2024, 1, 5), "0700.HK"), Decimal("310"))
        self.assertEqual(market.get_fx(date(2024, 1, 4), "HKD"), Decimal("0.90"))
        self.assertEqual(market.get_fx(date(2024, 1, 1), "CNY"), Decimal("1"))
        self.assertEqual(
            market.trading_calendar(date(2024, 1, 1), date(2024, 1, 6)),
            [date(2024, 1, 2), date(2024, 1, 5)],
        )
        # Missing symbol or date before first observation raises clear KeyError
        with self.assertRaises(KeyError):
            market.get_price_raw(date(2024, 1, 1), "0700.HK")
        with self.assertRaises(KeyError):
            market.get_price_raw(date(2024, 1, 2), "9999.HK")
        with self.assertRaises(KeyError):
            market.get_fx(date(2024, 1, 2), "USD")




class TestCoreLedgerEngine(unittest.TestCase):
    """Core accounting, FX, corporate actions, TWR, and rule interceptors."""


    def test_02_hk_buy_sell_fee_and_fx_fluctuation(self) -> None:
        """1. 港股买卖 + 手续费 + HKD_CNY 汇率波动."""
        market = MarketData(
            prices=[
                PricePoint(date(2024, 1, 1), "0700.HK", Decimal("300"), "HKD"),
                PricePoint(date(2024, 1, 2), "0700.HK", Decimal("300"), "HKD"),
                PricePoint(date(2024, 1, 3), "0700.HK", Decimal("320"), "HKD"),
                PricePoint(date(2024, 1, 4), "0700.HK", Decimal("320"), "HKD"),
            ],
            fx_points=[
                FxPoint(date(2024, 1, 1), "HKD_CNY", Decimal("0.90")),
                FxPoint(date(2024, 1, 2), "HKD_CNY", Decimal("0.90")),
                FxPoint(date(2024, 1, 3), "HKD_CNY", Decimal("0.95")),
                FxPoint(date(2024, 1, 4), "HKD_CNY", Decimal("0.92")),
            ],
        )
        opening = OpeningState(
            as_of=date(2024, 1, 1),
            cash={"CNY": Decimal("0"), "HKD": Decimal("100000"), "USD": Decimal("0")},
        )
        events = [
            TransactionEvent(
                event_id="buy_1",
                trade_date=date(2024, 1, 2),
                event_type="BUY",
                symbol="0700.HK",
                quantity=Decimal("100"),
                price=Decimal("300"),
                currency="HKD",
                fee=Decimal("100"),
            ),
            TransactionEvent(
                event_id="sell_1",
                trade_date=date(2024, 1, 4),
                event_type="SELL",
                symbol="0700.HK",
                quantity=Decimal("40"),
                price=Decimal("320"),
                currency="HKD",
                fee=Decimal("50"),
            ),
        ]
        res = replay_branch(events, [], opening, market, _make_fork())
        snaps = {s.snap_date: s for s in res.snapshots}


        # Day 1: 100,000 HKD * 0.90 = 90,000 CNY
        self.assertEqual(snaps[date(2024, 1, 1)].nav_cny, Decimal("90000.00"))
        # Day 2: Cash = 100000 - 30100 = 69900 HKD; Stock = 30000 HKD; Total = 99900 * 0.90 = 89910
        self.assertEqual(snaps[date(2024, 1, 2)].nav_cny, Decimal("89910.00"))
        # Day 3: Cash = 69900 HKD; Stock = 32000 HKD; Total = 101900 * 0.95 = 96805
        self.assertEqual(snaps[date(2024, 1, 3)].nav_cny, Decimal("96805.00"))
        # Day 4: Sold 40 @ 320 - 50 fee => +12750 HKD => Cash = 82650 HKD; Stock = 60*320 = 19200 HKD
        # Total = 101850 * 0.92 = 93702
        self.assertEqual(snaps[date(2024, 1, 4)].nav_cny, Decimal("93702.00"))
        self.assertEqual(res.final_holdings["0700.HK"].shares, Decimal("60"))
        self.assertEqual(res.final_holdings["0700.HK"].avg_cost_raw, Decimal("301"))


    def test_03_large_deposit_and_withdraw_preserve_twr(self) -> None:
        """2. 大额 DEPOSIT/WITHDRAW 下 twr_index 保持恒定（不被出入金污染）."""
        market = MarketData(
            prices=[
                PricePoint(date(2024, 1, 1), "600519.SH", Decimal("1000"), "CNY"),
                PricePoint(date(2024, 1, 2), "600519.SH", Decimal("1000"), "CNY"),
                PricePoint(date(2024, 1, 3), "600519.SH", Decimal("1000"), "CNY"),
                PricePoint(date(2024, 1, 4), "600519.SH", Decimal("1000"), "CNY"),
            ],
            fx_points=[],
        )
        opening = OpeningState(
            as_of=date(2024, 1, 1),
            cash={"CNY": Decimal("1000000"), "HKD": Decimal("0"), "USD": Decimal("0")},
        )
        events = [
            TransactionEvent(
                event_id="dep_1",
                trade_date=date(2024, 1, 2),
                event_type="DEPOSIT",
                gross_amount=Decimal("5000000"),
                currency="CNY",
            ),
            TransactionEvent(
                event_id="wd_1",
                trade_date=date(2024, 1, 3),
                event_type="WITHDRAW",
                gross_amount=Decimal("4000000"),
                currency="CNY",
            ),
        ]
        res = replay_branch(events, [], opening, market, _make_fork())
        for snap in res.snapshots:
            self.assertEqual(snap.twr_index, Decimal("1"))
            self.assertEqual(snap.twr_drawdown_pct, Decimal("0"))
        self.assertEqual(res.snapshots[-1].nav_cny, Decimal("2000000"))
        self.assertEqual(res.cumulative_net_deposits_cny, Decimal("1000000"))


    def test_04_cash_dividend_tax_20pct_vs_0pct(self) -> None:
        """3. CASH_DIVIDEND 税后入账（20% 港股通 vs 0% 红筹）及 gross_amount 直入."""
        market = MarketData(
            prices=[
                PricePoint(date(2024, 5, 1), "0700.HK", Decimal("300"), "HKD"),
                PricePoint(date(2024, 5, 2), "0700.HK", Decimal("300"), "HKD"),
                PricePoint(date(2024, 5, 1), "0941.HK", Decimal("70"), "HKD"),
                PricePoint(date(2024, 5, 2), "0941.HK", Decimal("70"), "HKD"),
            ],
            fx_points=[FxPoint(date(2024, 5, 1), "HKD_CNY", Decimal("0.90"))],
        )
        opening = OpeningState(
            as_of=date(2024, 5, 1),
            holdings={
                "0700.HK": HoldingPosition("0700.HK", Decimal("1000"), Decimal("300"), "HKD"),
                "0941.HK": HoldingPosition("0941.HK", Decimal("1000"), Decimal("70"), "HKD"),
            },
        )
        corp_actions = [
            # 20% Southbound Stock Connect withholding tax: 1000 * 5 * 0.8 = 4000 HKD
            TransactionEvent(
                event_id="div_0700",
                trade_date=date(2024, 5, 2),
                event_type="CASH_DIVIDEND",
                symbol="0700.HK",
                price=Decimal("5"),
                currency="HKD",
                extra={"tax_rate": "0.20"},
            ),
            # 0% Red-chip tax: 1000 * 3 * 1.0 = 3000 HKD
            TransactionEvent(
                event_id="div_0941",
                trade_date=date(2024, 5, 2),
                event_type="CASH_DIVIDEND",
                symbol="0941.HK",
                price=Decimal("3"),
                currency="HKD",
                extra={"tax_rate": "0"},
            ),
            # Explicit gross_amount direct credit: +500 HKD
            TransactionEvent(
                event_id="div_direct",
                trade_date=date(2024, 5, 2),
                event_type="CASH_DIVIDEND",
                symbol="0700.HK",
                gross_amount=Decimal("500"),
                currency="HKD",
            ),
        ]
        res = replay_branch([], corp_actions, opening, market, _make_fork(fork_date=date(2024, 5, 1)))
        day2 = res.snapshots[-1]
        # Free cash = (4000 + 3000 + 500) HKD * 0.90 = 6750 CNY
        self.assertEqual(day2.free_cash_cny, Decimal("6750.00"))
        self.assertEqual(day2.net_external_flow_cny, Decimal("0"))
        # TWR increased because dividends are investment returns, not external deposits
        self.assertGreater(day2.twr_index, Decimal("1"))


    def test_05_stock_split_conserves_market_value_and_cost(self) -> None:
        """4. STOCK_SPLIT 前后总市值与总成本守恒."""
        market = MarketData(
            prices=[
                PricePoint(date(2024, 6, 7), "NVDA", Decimal("1200"), "USD"),
                PricePoint(date(2024, 6, 10), "NVDA", Decimal("120"), "USD"),
            ],
            fx_points=[FxPoint(date(2024, 6, 7), "USD_CNY", Decimal("7.20"))],
        )
        opening = OpeningState(
            as_of=date(2024, 6, 7),
            holdings={
                "NVDA": HoldingPosition("NVDA", Decimal("10"), Decimal("800"), "USD"),
            },
        )
        corp_actions = [
            TransactionEvent(
                event_id="nvda_split_10_1",
                trade_date=date(2024, 6, 10),
                event_type="STOCK_SPLIT",
                symbol="NVDA",
                currency="USD",
                extra={"split_ratio": "10"},
            )
        ]
        res = replay_branch([], corp_actions, opening, market, _make_fork(fork_date=date(2024, 6, 7)))
        snap_before, snap_after = res.snapshots[0], res.snapshots[1]


        self.assertEqual(snap_before.nav_cny, snap_after.nav_cny)
        self.assertEqual(snap_after.twr_index, Decimal("1"))
        pos = res.final_holdings["NVDA"]
        self.assertEqual(pos.shares, Decimal("100"))
        self.assertEqual(pos.avg_cost_raw, Decimal("80"))
        self.assertEqual(pos.shares * pos.avg_cost_raw, Decimal("8000"))


    def test_06_tencent_in_specie_distribution_zero_nav_jump(self) -> None:
        """5. 腾讯式 IN_SPECIE_DISTRIBUTION（21 送 1 含碎股折现），除净日总净值零跳变."""
        market = MarketData(
            prices=[
                PricePoint(date(2022, 1, 19), "0700.HK", Decimal("420"), "HKD"),
                PricePoint(date(2022, 1, 20), "0700.HK", Decimal("410"), "HKD"),
                PricePoint(date(2022, 1, 20), "9618.HK", Decimal("210"), "HKD"),
            ],
            fx_points=[FxPoint(date(2022, 1, 19), "HKD_CNY", Decimal("0.82"))],
        )
        opening = OpeningState(
            as_of=date(2022, 1, 19),
            holdings={
                "0700.HK": HoldingPosition("0700.HK", Decimal("100"), Decimal("350"), "HKD"),
            },
        )
        corp_actions = [
            TransactionEvent(
                event_id="tcehy_jd_dist",
                trade_date=date(2022, 1, 20),
                event_type="IN_SPECIE_DISTRIBUTION",
                symbol="0700.HK",
                currency="HKD",
                extra={
                    "dist_symbol": "9618.HK",
                    "dist_ratio": "1/21",
                    "dist_ex_open_price": "210",
                    "fractional_cash_price": "210",
                },
            )
        ]
        res = replay_branch([], corp_actions, opening, market, _make_fork(fork_date=date(2022, 1, 19)))
        cum_snap, ex_snap = res.snapshots[0], res.snapshots[1]


        self.assertAlmostEqual(cum_snap.nav_cny, ex_snap.nav_cny, places=8)
        self.assertAlmostEqual(ex_snap.twr_index, Decimal("1"), places=12)
        self.assertEqual(res.final_holdings["9618.HK"].shares, Decimal("4"))
        self.assertEqual(res.final_holdings["9618.HK"].avg_cost_raw, Decimal("210"))
        # Fractional cash: 160 HKD * 0.82 = 131.20 CNY
        self.assertAlmostEqual(ex_snap.free_cash_cny, Decimal("131.20"), places=8)


    def test_07_sleeve_mode_auto_deposit_and_exact_twr(self) -> None:
        """6. allow_negative_cash_auto_deposit=True 自动补齐入金且 TWR 精确."""
        market = MarketData(
            prices=[
                PricePoint(date(2024, 1, 1), "0700.HK", Decimal("300"), "HKD"),
                PricePoint(date(2024, 1, 2), "0700.HK", Decimal("300"), "HKD"),
                PricePoint(date(2024, 1, 3), "0700.HK", Decimal("330"), "HKD"),
            ],
            fx_points=[FxPoint(date(2024, 1, 1), "HKD_CNY", Decimal("0.90"))],
        )
        opening = OpeningState(as_of=date(2024, 1, 1), sleeve_mode=True)
        events = [
            TransactionEvent(
                event_id="sleeve_buy",
                trade_date=date(2024, 1, 2),
                event_type="BUY",
                symbol="0700.HK",
                quantity=Decimal("100"),
                price=Decimal("300"),
                currency="HKD",
            )
        ]
        res = replay_branch(
            events,
            [],
            opening,
            market,
            _make_fork(policy=_baseline_policy(allow_negative_cash_auto_deposit=True)),
        )
        snaps = {s.snap_date: s for s in res.snapshots}


        # Auto-deposit = 30,000 HKD * 0.90 = 27,000 CNY
        self.assertEqual(snaps[date(2024, 1, 2)].net_external_flow_cny, Decimal("27000.00"))
        self.assertEqual(res.cumulative_net_deposits_cny, Decimal("27000.00"))
        self.assertEqual(snaps[date(2024, 1, 2)].twr_index, Decimal("1"))
        # Day 3: +10% price move => twr_index = 1.10
        self.assertEqual(snaps[date(2024, 1, 3)].twr_index, Decimal("1.1"))


    def test_08_bel008_ratchet_inflow_and_basket_floor_protection(self) -> None:
        """7a. BEL-008 棘轮篮子：卖出流入抬高水位 + 常规期守 200 万底线（截断与跳过）."""
        market = MarketData(
            prices=[
                PricePoint(date(2024, 1, 1), "A.HK", Decimal("100"), "CNY"),
                PricePoint(date(2024, 1, 2), "A.HK", Decimal("100"), "CNY"),
                PricePoint(date(2024, 1, 3), "A.HK", Decimal("95"), "CNY"),
                PricePoint(date(2024, 1, 4), "A.HK", Decimal("95"), "CNY"),
            ],
            fx_points=[],
        )
        opening = OpeningState(
            as_of=date(2024, 1, 1),
            holdings={"A.HK": HoldingPosition("A.HK", Decimal("10000"), Decimal("100"), "CNY")},
            basket_cash_cny=Decimal("1800000"),
        )
        events = [
            # Sell 5000 shares @ 100 = 500,000 CNY -> ratchet pushes basket to 2,300,000 CNY
            TransactionEvent(
                event_id="sell_ratchet",
                trade_date=date(2024, 1, 2),
                event_type="SELL",
                symbol="A.HK",
                quantity=Decimal("5000"),
                price=Decimal("100"),
                currency="CNY",
            ),
            # Day 3: main_dd = -5% (not deep bear). Try buying 5000 @ 95 = 475,000 CNY.
            # Excess above 2,000,000 floor = 300,000 CNY -> floor(300000 / 95) = 3157 shares.
            TransactionEvent(
                event_id="buy_truncated",
                trade_date=date(2024, 1, 3),
                event_type="BUY",
                symbol="A.HK",
                quantity=Decimal("5000"),
                price=Decimal("95"),
                currency="CNY",
            ),
            # Day 4: basket is 2,000,085 CNY (< 1 share of 95 CNY excess -> skipped!)
            TransactionEvent(
                event_id="buy_skipped",
                trade_date=date(2024, 1, 4),
                event_type="BUY",
                symbol="A.HK",
                quantity=Decimal("100"),
                price=Decimal("95"),
                currency="CNY",
            ),
        ]
        policy = _baseline_policy(
            basket_floor_cny=Decimal("2000000"),
            basket_ratchet_enabled=True,
            enforce_basket_floor_on_buy=True,
        )
        res = replay_branch(events, [], opening, market, _make_fork(policy=policy))
        snaps = {s.snap_date: s for s in res.snapshots}


        self.assertEqual(snaps[date(2024, 1, 2)].basket_cny, Decimal("2300000"))
        self.assertEqual(snaps[date(2024, 1, 2)].basket_high_water_cny, Decimal("2300000"))
        # Normal regime with ratchet enabled: basket locked at 2,300,000 (not drawn for normal buys)
        self.assertEqual(snaps[date(2024, 1, 3)].basket_cny, Decimal("2300000"))
        self.assertGreaterEqual(snaps[date(2024, 1, 3)].basket_cny, Decimal("2000000"))
        self.assertEqual(res.final_holdings["A.HK"].shares, Decimal("5000"))
        self.assertEqual(snaps[date(2024, 1, 4)].basket_cny, Decimal("2300000"))


        codes = [log.rule_code for log in res.interventions]
        self.assertIn("BEL008_RATCHET_INFLOW", codes)
        self.assertEqual(codes.count("BEL008_BASKET_FLOOR_PROTECTED"), 2)


    def test_09_bel008_deep_bear_reflow_allows_crossing_floor(self) -> None:
        """7b. BEL-008 深熊回流（main_dd <= -35%）允许动用高于200万底线的超额部分，且200万底线永不击穿."""
        market = MarketData(
            prices=[
                PricePoint(date(2024, 1, 1), "A.HK", Decimal("100"), "CNY"),
                PricePoint(date(2024, 1, 2), "A.HK", Decimal("50"), "CNY"),  # -50% deep bear
                PricePoint(date(2024, 1, 3), "A.HK", Decimal("50"), "CNY"),  # remains <= -35% after inflow
            ],
            fx_points=[],
        )
        opening = OpeningState(
            as_of=date(2024, 1, 1),
            holdings={"A.HK": HoldingPosition("A.HK", Decimal("10000"), Decimal("100"), "CNY")},
            basket_cash_cny=Decimal("2400000"),  # 400k excess above 2M floor
        )
        events = [
            TransactionEvent(
                event_id="deep_bear_buy",
                trade_date=date(2024, 1, 2),
                event_type="BUY",
                symbol="A.HK",
                quantity=Decimal("6000"),  # 300k <= 400k excess -> full execute
                price=Decimal("50"),
                currency="CNY",
            ),
            TransactionEvent(
                event_id="deep_bear_buy_too_big",
                trade_date=date(2024, 1, 3),
                event_type="BUY",
                symbol="A.HK",
                quantity=Decimal("5000"),  # 250k > 100k remaining excess -> truncated to 2000 shares
                price=Decimal("50"),
                currency="CNY",
            ),
        ]
        policy = _baseline_policy(
            basket_floor_cny=Decimal("2000000"),
            basket_ratchet_enabled=True,
            enforce_basket_floor_on_buy=True,
            deep_bear_reflow_dd=Decimal("-0.35"),
        )
        res = replay_branch(events, [], opening, market, _make_fork(policy=policy))
        day3 = res.snapshots[-1]


        # First 6000 shares (300k) reflows excess; second truncated to 2000 shares (100k) -> floor 2,000,000 NEVER breached!
        self.assertEqual(res.final_holdings["A.HK"].shares, Decimal("18000"))
        self.assertGreaterEqual(day3.basket_cny, Decimal("2000000"))
        self.assertEqual(day3.basket_cny, Decimal("2000000"))
        self.assertTrue(any(l.rule_code == "BEL008_DEEP_BEAR_REFLOW" for l in res.interventions))
        self.assertTrue(any(l.rule_code == "BEL008_BASKET_FLOOR_PROTECTED" for l in res.interventions))


    def test_10_bel011_horizontal_swap_blocked_within_14_days(self) -> None:
        """8. BEL-011 高位横向换仓拦截（14 天内卖 A 买 B 被拦截至篮子并记日志，超过 14 天放行）."""
        market = MarketData(
            prices=[
                PricePoint(date(2024, 1, 1), "A.HK", Decimal("100"), "CNY"),
                PricePoint(date(2024, 1, 1), "B.HK", Decimal("50"), "CNY"),
                PricePoint(date(2024, 1, 10), "A.HK", Decimal("100"), "CNY"),
                PricePoint(date(2024, 1, 10), "B.HK", Decimal("50"), "CNY"),
                PricePoint(date(2024, 1, 20), "A.HK", Decimal("100"), "CNY"),
                PricePoint(date(2024, 1, 20), "B.HK", Decimal("50"), "CNY"),
            ],
            fx_points=[],
        )
        opening = OpeningState(
            as_of=date(2024, 1, 1),
            holdings={"A.HK": HoldingPosition("A.HK", Decimal("1000"), Decimal("100"), "CNY")},
        )
        events = [
            TransactionEvent(
                event_id="sell_a",
                trade_date=date(2024, 1, 1),
                event_type="SELL",
                symbol="A.HK",
                quantity=Decimal("1000"),
                price=Decimal("100"),
                currency="CNY",
            ),
            # 9 days later (<= 14d): blocked to basket!
            TransactionEvent(
                event_id="buy_b_blocked",
                trade_date=date(2024, 1, 10),
                event_type="BUY",
                symbol="B.HK",
                quantity=Decimal("2000"),
                price=Decimal("50"),
                currency="CNY",
            ),
            # 19 days later (> 14d): allowed!
            TransactionEvent(
                event_id="buy_b_allowed",
                trade_date=date(2024, 1, 20),
                event_type="BUY",
                symbol="B.HK",
                quantity=Decimal("1000"),
                price=Decimal("50"),
                currency="CNY",
            ),
        ]
        policy = _baseline_policy(forbid_high_val_horizontal_swap=True, swap_window_days=14)
        res = replay_branch(events, [], opening, market, _make_fork(policy=policy))
        snaps = {s.snap_date: s for s in res.snapshots}


        # On Jan 10, buy_b_blocked was intercepted and 100,000 CNY moved into BASKET_T2
        self.assertEqual(snaps[date(2024, 1, 10)].basket_cny, Decimal("100000"))
        self.assertEqual(snaps[date(2024, 1, 10)].main_equity_cny, Decimal("0"))
        # On Jan 20, buy_b_allowed succeeded (1000 shares @ 50 = 50,000 CNY)
        self.assertEqual(res.final_holdings["B.HK"].shares, Decimal("1000"))
        self.assertEqual(
            [l.rule_code for l in res.interventions],
            ["BEL011_SWAP_BLOCKED"],
        )
        self.assertEqual(res.interventions[0].action_taken, "SKIP_TO_BASKET")


    def test_11_bel014_skip_predicates_by_symbol_and_date_range(self) -> None:
        """9. BEL-014 skip_predicates 按标的+日期区间跳过左侧买入."""
        market = MarketData(
            prices=[
                PricePoint(date(2024, 1, 1), "9988.HK", Decimal("80"), "CNY"),
                PricePoint(date(2024, 2, 1), "9988.HK", Decimal("70"), "CNY"),
                PricePoint(date(2024, 4, 1), "9988.HK", Decimal("75"), "CNY"),
            ],
            fx_points=[],
        )
        opening = OpeningState(
            as_of=date(2024, 1, 1),
            cash={"CNY": Decimal("100000"), "HKD": Decimal("0"), "USD": Decimal("0")},
        )
        events = [
            TransactionEvent(
                event_id="left_buy_feb",
                trade_date=date(2024, 2, 1),
                event_type="BUY",
                symbol="9988.HK",
                quantity=Decimal("100"),
                price=Decimal("70"),
                currency="CNY",
                discipline_tag="LEFT_SIDE_ADD",
            ),
            TransactionEvent(
                event_id="normal_buy_apr",
                trade_date=date(2024, 4, 1),
                event_type="BUY",
                symbol="9988.HK",
                quantity=Decimal("100"),
                price=Decimal("75"),
                currency="CNY",
                discipline_tag="NORMAL_ADD",
            ),
        ]
        fork = _make_fork(
            fork_id="no_left_add",
            fork_date=date(2024, 1, 1),
            skip_predicates=(
                {
                    "symbol": "9988.HK",
                    "event_type": "BUY",
                    "discipline_tag": "LEFT_SIDE_ADD",
                    "start_date": "2024-01-15",
                    "end_date": "2024-03-15",
                },
            ),
        )
        res = replay_branch(events, [], opening, market, fork)
        self.assertEqual(res.final_holdings["9988.HK"].shares, Decimal("100"))
        self.assertEqual([e.event_id for e in res.executed_events], ["normal_buy_apr"])
        self.assertEqual(len(res.interventions), 1)
        self.assertEqual(res.interventions[0].rule_code, "FORK_SKIP_PREDICATE")


    def test_12_main_dd_40_alert_only_never_auto_sells(self) -> None:
        """10. -40% 主仓回撤仅触发 MAIN_DD_40_FORCE_REVIEW 警报，绝不自动卖出."""
        market = MarketData(
            prices=[
                PricePoint(date(2024, 1, 1), "0700.HK", Decimal("400"), "CNY"),
                PricePoint(date(2024, 1, 2), "0700.HK", Decimal("240"), "CNY"),  # -40%
                PricePoint(date(2024, 1, 3), "0700.HK", Decimal("200"), "CNY"),  # -50%
            ],
            fx_points=[],
        )
        opening = OpeningState(
            as_of=date(2024, 1, 1),
            holdings={"0700.HK": HoldingPosition("0700.HK", Decimal("1000"), Decimal("400"), "CNY")},
            living_pool_cny=Decimal("1500000"),
        )
        res = replay_branch([], [], opening, market, _make_fork())
        snaps = {s.snap_date: s for s in res.snapshots}


        self.assertNotIn("MAIN_DD_40_FORCE_REVIEW", snaps[date(2024, 1, 1)].alerts_triggered)
        self.assertIn("MAIN_DD_40_FORCE_REVIEW", snaps[date(2024, 1, 2)].alerts_triggered)
        self.assertIn("MAIN_DD_40_FORCE_REVIEW", snaps[date(2024, 1, 3)].alerts_triggered)
        self.assertEqual(snaps[date(2024, 1, 2)].main_drawdown_pct, Decimal("-0.4"))
        # Iron rule: shares remain 1000, zero automatic sells executed!
        self.assertEqual(res.final_holdings["0700.HK"].shares, Decimal("1000"))
        self.assertEqual(res.executed_events, [])


    def test_13_exclude_t_trade_sandbox_filters_t_trades(self) -> None:
        """11. exclude_t_trade_sandbox=True 过滤做 T 实验."""
        market = MarketData(
            prices=[
                PricePoint(date(2024, 3, 1), "0700.HK", Decimal("300"), "CNY"),
                PricePoint(date(2024, 3, 2), "0700.HK", Decimal("305"), "CNY"),
            ],
            fx_points=[],
        )
        opening = OpeningState(
            as_of=date(2024, 3, 1),
            cash={"CNY": Decimal("100000"), "HKD": Decimal("0"), "USD": Decimal("0")},
            holdings={"0700.HK": HoldingPosition("0700.HK", Decimal("100"), Decimal("300"), "CNY")},
        )
        events = [
            TransactionEvent(
                event_id="t_trade_sell",
                trade_date=date(2024, 3, 2),
                event_type="SELL",
                symbol="0700.HK",
                quantity=Decimal("20"),
                price=Decimal("305"),
                currency="CNY",
                is_t_trade_sandbox=True,
            ),
            TransactionEvent(
                event_id="real_buy",
                trade_date=date(2024, 3, 2),
                event_type="BUY",
                symbol="0700.HK",
                quantity=Decimal("10"),
                price=Decimal("305"),
                currency="CNY",
                is_t_trade_sandbox=False,
            ),
        ]
        policy = _baseline_policy(exclude_t_trade_sandbox=True)
        res = replay_branch(events, [], opening, market, _make_fork(fork_date=date(2024, 3, 1), policy=policy))
        self.assertEqual([e.event_id for e in res.executed_events], ["real_buy"])
        self.assertEqual(res.final_holdings["0700.HK"].shares, Decimal("110"))
        self.assertEqual(res.interventions[0].rule_code, "EXCLUDE_T_SANDBOX")


    def test_14_run_forks_isolation_no_state_pollution(self) -> None:
        """12. run_forks() 多分支并行无状态污染."""
        market = MarketData(
            prices=[
                PricePoint(date(2024, 1, 1), "0700.HK", Decimal("300"), "CNY"),
                PricePoint(date(2024, 1, 2), "0700.HK", Decimal("360"), "CNY"),
            ],
            fx_points=[],
        )
        opening = OpeningState(
            as_of=date(2024, 1, 1),
            cash={"CNY": Decimal("300000"), "HKD": Decimal("0"), "USD": Decimal("0")},
        )
        events = [
            TransactionEvent(
                event_id="buy_tcehy",
                trade_date=date(2024, 1, 1),
                event_type="BUY",
                symbol="0700.HK",
                quantity=Decimal("1000"),
                price=Decimal("300"),
                currency="CNY",
            )
        ]
        forks = [
            _make_fork(fork_id="actual", fork_date=date(2024, 1, 1)),
            _make_fork(
                fork_id="skip_buy",
                fork_date=date(2024, 1, 1),
                skip_event_ids=("buy_tcehy",),
            ),
        ]
        results = run_forks(events, [], opening, market, forks)


        # Opening state must remain untouched
        self.assertEqual(opening.cash["CNY"], Decimal("300000"))
        self.assertEqual(opening.holdings, {})


        # Branches diverged cleanly
        self.assertEqual(results["actual"].snapshots[-1].nav_cny, Decimal("360000"))
        self.assertEqual(results["actual"].final_holdings["0700.HK"].shares, Decimal("1000"))
        self.assertEqual(results["skip_buy"].snapshots[-1].nav_cny, Decimal("300000"))
        self.assertEqual(results["skip_buy"].final_holdings, {})


    def test_15_all_daily_alerts_and_dry_powder_ratio(self) -> None:
        """13. 全部四类日频警报与 dry_powder_ratio 精确口径."""
        policy = RulePolicy(
            policy_id="strict",
            name="Strict Alerts",
            living_pool_floor_cny=Decimal("1200000"),
            basket_floor_cny=Decimal("2000000"),
            main_dd_review_alert=Decimal("-0.40"),
            basket_dd_review_alert=Decimal("-0.15"),
            max_single_stock_warn=Decimal("0.85"),
        )
        view = LedgerStateView(
            branch_id="test",
            snap_date=date(2024, 7, 1),
            nav_cny=Decimal("5000000"),
            living_pool_cny=Decimal("1100000"),
            basket_cny=Decimal("1700000"),
            basket_high_water_cny=Decimal("2000000"),
            main_equity_cny=Decimal("2200000"),
            free_cash_cny=Decimal("0"),
            main_drawdown_pct=Decimal("-0.42"),
            basket_drawdown_pct=Decimal("-0.15"),
            max_single_weight=Decimal("0.86"),
        )
        alerts = evaluate_daily_alerts(view, policy)
        self.assertEqual(
            alerts,
            (
                "MAIN_DD_40_FORCE_REVIEW",
                "BASKET_DD_15_FORCE_REVIEW",
                "LIVING_POOL_BREACH",
                "BEL001_SINGLE_STOCK_OVER_85",
            ),
        )


        # Verify dry_powder_ratio = (free_cash + max(0, basket - floor)) / nav
        market = MarketData(
            prices=[PricePoint(date(2024, 7, 1), "A.HK", Decimal("100"), "CNY")],
            fx_points=[],
        )
        opening = OpeningState(
            as_of=date(2024, 7, 1),
            cash={"CNY": Decimal("500000"), "HKD": Decimal("0"), "USD": Decimal("0")},
            basket_cash_cny=Decimal("2500000"),
            living_pool_cny=Decimal("1200000"),
            holdings={"A.HK": HoldingPosition("A.HK", Decimal("8000"), Decimal("100"), "CNY")},
        )
        res = replay_branch([], [], opening, market, _make_fork(fork_date=date(2024, 7, 1), policy=policy))
        # nav = 500k + 2500k + 1200k + 800k = 5,000,000
        # dry_powder = (500k + (2500k - 2000k)) / 5000k = 1000k / 5000k = 0.20
        self.assertEqual(res.snapshots[0].dry_powder_ratio, Decimal("0.2"))


    def test_16_debt_borrow_repay_and_fork_override(self) -> None:
        """14. DEBT_BORROW/DEBT_REPAY 负债核算与 DecisionFork.overrides 覆盖."""
        market = MarketData(
            prices=[
                PricePoint(date(2024, 1, 1), "A.HK", Decimal("100"), "CNY"),
                PricePoint(date(2024, 1, 2), "A.HK", Decimal("100"), "CNY"),
            ],
            fx_points=[],
        )
        opening = OpeningState(
            as_of=date(2024, 1, 1),
            cash={"CNY": Decimal("100000"), "HKD": Decimal("0"), "USD": Decimal("0")},
        )
        events = [
            TransactionEvent(
                event_id="borrow_1",
                trade_date=date(2024, 1, 1),
                event_type="DEBT_BORROW",
                gross_amount=Decimal("50000"),
                currency="CNY",
            ),
            TransactionEvent(
                event_id="repay_1",
                trade_date=date(2024, 1, 2),
                event_type="DEBT_REPAY",
                gross_amount=Decimal("20000"),
                currency="CNY",
                fee=Decimal("100"),
            ),
        ]
        # Override repay_1 to repay full 50,000 with 0 fee
        override_repay = TransactionEvent(
            event_id="repay_1",
            trade_date=date(2024, 1, 2),
            event_type="DEBT_REPAY",
            gross_amount=Decimal("50000"),
            currency="CNY",
            fee=Decimal("0"),
        )
        fork = _make_fork(fork_id="full_repay", fork_date=date(2024, 1, 2), overrides=(override_repay,))
        res = replay_branch(events, [], opening, market, fork)
        day1, day2 = res.snapshots[0], res.snapshots[1]


        self.assertEqual(day1.free_cash_cny, Decimal("150000"))
        self.assertEqual(day1.liabilities_cny, Decimal("50000"))
        self.assertEqual(day1.nav_cny, Decimal("100000"))
        self.assertEqual(day2.free_cash_cny, Decimal("100000"))
        self.assertEqual(day2.liabilities_cny, Decimal("0"))
        self.assertEqual(day2.nav_cny, Decimal("100000"))
        self.assertEqual(day2.twr_index, Decimal("1"))


    def test_17_rule_helpers_direct_contracts_and_json_roundtrip(self) -> None:
        """15. rules.py 独立函数签名契约与 BranchResult JSON 序列化往返."""
        policy = _baseline_policy(basket_ratchet_enabled=True)
        sell_ev = TransactionEvent(
            event_id="s1",
            trade_date=date(2024, 2, 1),
            event_type="SELL",
            symbol="0700.HK",
            track="MAIN_T1",
            quantity=Decimal("100"),
            price=Decimal("300"),
            currency="CNY",
        )
        # Direct 3-arg call returns Track strictly per contract
        dest_track = evaluate_sell_routing(sell_ev, Decimal("30000"), policy)
        self.assertEqual(dest_track, "BASKET_T2")


        # Event before fork_date is never skipped
        fork = _make_fork(fork_date=date(2024, 3, 1), skip_event_ids=("s1",))
        self.assertEqual(should_skip_event(sell_ev, fork), (False, None))


        # Direct evaluate_buy_interception with tuple recent_sells
        buy_ev = TransactionEvent(
            event_id="b1",
            trade_date=date(2024, 2, 5),
            event_type="BUY",
            symbol="9988.HK",
            track="MAIN_T1",
            quantity=Decimal("100"),
            price=Decimal("80"),
            currency="CNY",
        )
        action, qty, logs = evaluate_buy_interception(
            buy_ev,
            {"branch_id": "unit", "fx_to_cny": Decimal("1")},
            _baseline_policy(forbid_high_val_horizontal_swap=True),
            recent_sells=[(date(2024, 2, 1), "0700.HK")],
        )
        self.assertEqual(action, "SKIP_TO_BASKET")
        self.assertEqual(qty, Decimal("0"))
        self.assertEqual(logs[0].rule_code, "BEL011_SWAP_BLOCKED")


        # BranchResult to_dict/from_dict roundtrip
        market = MarketData([PricePoint(date(2024, 2, 1), "0700.HK", Decimal("300"), "CNY")], [])
        opening = OpeningState(
            as_of=date(2024, 2, 1),
            holdings={"0700.HK": HoldingPosition("0700.HK", Decimal("100"), Decimal("250"), "CNY")},
        )
        res = replay_branch([sell_ev], [], opening, market, _make_fork(fork_date=date(2024, 2, 1), policy=policy))
        restored = BranchResult.from_dict(res.to_dict())
        self.assertEqual(restored.branch_id, res.branch_id)
        self.assertEqual(len(restored.snapshots), len(res.snapshots))
        self.assertEqual(restored.snapshots[0].basket_cny, Decimal("30000"))
        self.assertEqual(restored.interventions[0].rule_code, "BEL008_RATCHET_INFLOW")


    def test_18_basket_proxy_etf_loss_dd15_alert_and_deep_bear_reflow(self) -> None:
        """16. 蓄水池投入红利ETF proxy 后真实计入涨跌、触发 -15% 警报，深熊回流卖出承亏且不破200万底线."""
        market = MarketData(
            prices=[
                # Main stock drops -40% on day 3 (triggers deep bear <= -35%)
                PricePoint(date(2025, 1, 1), "0700.HK", Decimal("100"), "CNY"),
                PricePoint(date(2025, 1, 2), "0700.HK", Decimal("90"), "CNY"),
                PricePoint(date(2025, 1, 3), "0700.HK", Decimal("50"), "CNY"),
                # Dividend ETF drops -20% on day 2 (triggers -15% alert) and stays at 0.8 on day 3
                PricePoint(date(2025, 1, 1), "510880.SS", Decimal("10"), "CNY"),
                PricePoint(date(2025, 1, 2), "510880.SS", Decimal("8"), "CNY"),
                PricePoint(date(2025, 1, 3), "510880.SS", Decimal("8"), "CNY"),
            ],
            fx_points=[],
        )
        opening = OpeningState(
            as_of=date(2025, 1, 1),
            cash={"CNY": Decimal("0"), "HKD": Decimal("0"), "USD": Decimal("0")},
            basket_cash_cny=Decimal("3000000"),  # 300w deployed 100% into 510880.SS @ 10 -> 300k units
            holdings={
                "0700.HK": HoldingPosition("0700.HK", Decimal("10000"), Decimal("100"), "CNY")
            },
        )
        events = [
            # On day 3 (deep bear -50%), try to buy 500,000 CNY (10,000 shares @ 50) of 0700.HK.
            # Basket fell from 300w -> 240w (300k units * 8). Excess above 200w floor = 40w!
            # So only 40w (8,000 shares @ 50) can reflow (50k units sold at depressed price 8), 200w floor stays intact.
            TransactionEvent(
                event_id="deep_bear_buy",
                trade_date=date(2025, 1, 3),
                event_type="BUY",
                symbol="0700.HK",
                track="MAIN_T1",
                quantity=Decimal("10000"),
                price=Decimal("50"),
                currency="CNY",
            ),
        ]
        policy = RulePolicy(
            policy_id="bel008_etf",
            name="BEL-008 100% Dividend ETF",
            basket_floor_cny=Decimal("2000000"),
            basket_ratchet_enabled=True,
            enforce_basket_floor_on_buy=True,
            deep_bear_reflow_dd=Decimal("-0.35"),
            basket_dd_review_alert=Decimal("-0.15"),
            basket_proxy_symbol="510880.SS",
            basket_proxy_currency="CNY",
            basket_proxy_weight=Decimal("1.0"),
            allow_negative_cash_auto_deposit=False,
        )
        res = replay_branch(events, [], opening, market, _make_fork(fork_date=date(2025, 1, 1), policy=policy))
        snaps = {s.snap_date: s for s in res.snapshots}

        # Day 1: 300w basket + 100w main = 400w
        self.assertEqual(snaps[date(2025, 1, 1)].basket_cny, Decimal("3000000"))
        self.assertNotIn("BASKET_DD_15_FORCE_REVIEW", snaps[date(2025, 1, 1)].alerts_triggered)

        # Day 2: ETF -20% -> basket drops to 240w, alert fires, NO auto-sell!
        self.assertEqual(snaps[date(2025, 1, 2)].basket_cny, Decimal("2400000"))
        self.assertIn("BASKET_DD_15_FORCE_REVIEW", snaps[date(2025, 1, 2)].alerts_triggered)

        # Day 3: deep bear -50%, basket only has 40w excess above 200w floor; buy is trimmed to 8,000 shares (40w), floor intact at 200w
        self.assertEqual(snaps[date(2025, 1, 3)].basket_cny, Decimal("2000000"))
        self.assertEqual(res.final_holdings["0700.HK"].shares, Decimal("18000"))


    def test_19_basket_50_50_split_and_mmf_yield(self) -> None:
        """17. 50/50 货基+红利ETF 蓄水池配置：现金端按年化计息、ETF端按真实行情波动."""
        market = MarketData(
            prices=[
                PricePoint(date(2025, 1, 1), "510880.SS", Decimal("10"), "CNY"),
                PricePoint(date(2026, 1, 1), "510880.SS", Decimal("11"), "CNY"),  # +10%
            ],
            fx_points=[],
        )
        opening = OpeningState(
            as_of=date(2025, 1, 1),
            basket_cash_cny=Decimal("2000000"),  # 100w MMF @ 2% + 100w ETF @ +10%
        )
        policy = RulePolicy(
            policy_id="bel008_50_50",
            name="50% MMF + 50% ETF",
            basket_floor_cny=Decimal("2000000"),
            basket_proxy_symbol="510880.SS",
            basket_proxy_currency="CNY",
            basket_proxy_weight=Decimal("0.5"),
            basket_cash_annual_yield=Decimal("0.02"),
        )
        res = replay_branch([], [], opening, market, _make_fork(fork_date=date(2025, 1, 1), policy=policy))
        # After 365 days: cash 100w * 1.02 = 102w; ETF 100w * 1.10 = 110w -> total 212w (+6.0%)
        final_basket = res.snapshots[-1].basket_cny
        self.assertAlmostEqual(float(final_basket), 2120000.0, places=2)
        self.assertAlmostEqual(float(res.snapshots[-1].twr_index), 1.06, places=4)


    def test_20_proportional_and_capped_ratchet(self) -> None:
        """18. 比例抽水棘轮 (30%) 与净值占比封顶 (30% NAV) 保留换仓能力且不抽干主仓."""
        market = MarketData(
            prices=[
                PricePoint(date(2025, 1, 1), "1810.HK", Decimal("100"), "CNY"),
                PricePoint(date(2025, 1, 2), "1810.HK", Decimal("100"), "CNY"),
                PricePoint(date(2025, 1, 2), "0700.HK", Decimal("100"), "CNY"),
            ],
            fx_points=[],
        )
        # NAV = 1000w (800w main + 200w basket)
        opening = OpeningState(
            as_of=date(2025, 1, 1),
            basket_cash_cny=Decimal("2000000"),
            holdings={"1810.HK": HoldingPosition("1810.HK", Decimal("80000"), Decimal("50"), "CNY")},
        )
        events = [
            # Sell 500w of 1810.HK on day 2, then try to rotate 400w into 0700.HK
            TransactionEvent(
                event_id="sell_mi",
                trade_date=date(2025, 1, 2),
                event_type="SELL",
                symbol="1810.HK",
                track="MAIN_T1",
                quantity=Decimal("50000"),
                price=Decimal("100"),
                currency="CNY",
            ),
            TransactionEvent(
                event_id="buy_tc",
                trade_date=date(2025, 1, 2),
                event_type="BUY",
                symbol="0700.HK",
                track="MAIN_T1",
                quantity=Decimal("40000"),
                price=Decimal("100"),
                currency="CNY",
            ),
        ]
        # Case A: 30% proportional skim -> 150w to basket (total 350w), 350w free cash -> buy_tc truncated to 350w!
        p_prop = RulePolicy(
            policy_id="prop30",
            name="30% Skim",
            basket_floor_cny=Decimal("2000000"),
            basket_ratchet_enabled=True,
            enforce_basket_floor_on_buy=True,
            basket_ratchet_inflow_ratio=Decimal("0.30"),
            allow_negative_cash_auto_deposit=False,
        )
        r_prop = replay_branch(events, [], opening, market, _make_fork(fork_date=date(2025, 1, 1), policy=p_prop))
        self.assertEqual(r_prop.snapshots[-1].basket_cny, Decimal("3500000"))
        self.assertEqual(r_prop.final_holdings["0700.HK"].shares, Decimal("35000"))

        # Case B: 50% skim capped at 30% NAV (=300w) -> basket has 200w, room=100w -> 100w to basket (total 300w), 400w free cash -> buy_tc executes FULL 400w!
        p_cap = RulePolicy(
            policy_id="cap30",
            name="50% Skim Cap 30% NAV",
            basket_floor_cny=Decimal("2000000"),
            basket_ratchet_enabled=True,
            enforce_basket_floor_on_buy=True,
            basket_ratchet_inflow_ratio=Decimal("0.50"),
            basket_ratchet_cap_nav_pct=Decimal("0.30"),
            allow_negative_cash_auto_deposit=False,
        )
        r_cap = replay_branch(events, [], opening, market, _make_fork(fork_date=date(2025, 1, 1), policy=p_cap))
        self.assertEqual(r_cap.snapshots[-1].basket_cny, Decimal("3000000"))
        self.assertEqual(r_cap.final_holdings["0700.HK"].shares, Decimal("40000"))


    def test_21_main_dividend_and_in_specie_frac_cash_no_drawdown_pollution(self) -> None:
        """19. 主仓现金分红与实物分派碎股折现扣减 daily_main_net_flow_cny，除息日不误算主仓回撤."""
        market = MarketData(
            prices=[
                PricePoint(date(2025, 6, 1), "DIV_CO.HK", Decimal("20"), "HKD"),
                PricePoint(date(2025, 6, 2), "DIV_CO.HK", Decimal("18"), "HKD"),  # -2 HKD ex-div drop
            ],
            fx_points=[FxPoint(date(2025, 6, 1), "HKD_CNY", Decimal("0.90"))],
        )
        opening = OpeningState(
            as_of=date(2025, 6, 1),
            holdings={"DIV_CO.HK": HoldingPosition("DIV_CO.HK", Decimal("1000"), Decimal("20"), "HKD", "MAIN_T1")},
        )
        # 2 HKD/share cash dividend lands in free cash on ex-div day
        divs = [
            TransactionEvent(
                event_id="div_ex_1",
                trade_date=date(2025, 6, 2),
                event_type="CASH_DIVIDEND",
                symbol="DIV_CO.HK",
                track="MAIN_T1",
                price=Decimal("2"),
                currency="HKD",
                extra={"tax_rate": "0"},
            )
        ]
        res = replay_branch([], divs, opening, market, _make_fork(fork_date=date(2025, 6, 1)))
        day2 = res.snapshots[-1]
        self.assertEqual(day2.main_drawdown_pct, Decimal("0"))
        self.assertEqual(day2.twr_index, Decimal("1"))
        self.assertEqual(day2.free_cash_cny, Decimal("1800.00"))


    def test_22_intraday_prev_dt_eliminates_lookahead_bias(self) -> None:
        """20. 日内 SELL 封顶估值与 BUY 回撤检查均采用 prev_dt 估值，彻底消除日内前视偏差."""
        market = MarketData(
            prices=[
                PricePoint(date(2025, 1, 1), "A.HK", Decimal("100"), "CNY"),
                PricePoint(date(2025, 1, 1), "B.HK", Decimal("100"), "CNY"),
                # On Day 2 EOD, A.HK crashes -50% to 50!
                PricePoint(date(2025, 1, 2), "A.HK", Decimal("50"), "CNY"),
                PricePoint(date(2025, 1, 2), "B.HK", Decimal("100"), "CNY"),
            ],
            fx_points=[],
        )
        opening = OpeningState(
            as_of=date(2025, 1, 1),
            basket_cash_cny=Decimal("2500000"),  # 500k excess above 2M floor
            holdings={"A.HK": HoldingPosition("A.HK", Decimal("10000"), Decimal("100"), "CNY", "MAIN_T1")},
        )
        # On Day 2, try to buy B.HK (not A.HK). Because A.HK's -50% crash is only known at EOD dt,
        # causal prev_dt valuation sees A.HK=100 (main_dd=0% > -35%), so deep-bear reflow MUST NOT trigger!
        buy_b = TransactionEvent(
            event_id="buy_b_day2",
            trade_date=date(2025, 1, 2),
            event_type="BUY",
            symbol="B.HK",
            track="MAIN_T1",
            quantity=Decimal("1000"),
            price=Decimal("100"),
            currency="CNY",
        )
        pol = _baseline_policy(
            basket_floor_cny=Decimal("2000000"),
            basket_ratchet_enabled=True,
            enforce_basket_floor_on_buy=True,
            deep_bear_reflow_dd=Decimal("-0.35"),
            allow_negative_cash_auto_deposit=False,
        )
        res = replay_branch([buy_b], [], opening, market, _make_fork(fork_date=date(2025, 1, 1), policy=pol))
        self.assertNotIn("B.HK", res.final_holdings)
        self.assertEqual(res.snapshots[-1].basket_cny, Decimal("2500000"))
        self.assertFalse(any(l.rule_code == "BEL008_DEEP_BEAR_REFLOW" for l in res.interventions))


    def test_23_stock_split_bonus_shares_and_validation_errors(self) -> None:
        """21. STOCK_SPLIT 原生支持 bonus_shares 按 quantity 增股，缺必填字段抛出清晰 ValueError."""
        market = MarketData(
            prices=[
                PricePoint(date(2024, 7, 10), "BANK_A.SZ", Decimal("15"), "CNY"),
            ],
            fx_points=[],
        )
        opening = OpeningState(
            as_of=date(2024, 7, 10),
            holdings={"BANK_A.SZ": HoldingPosition("BANK_A.SZ", Decimal("1000"), Decimal("19.50"), "CNY")},
        )
        bonus_ev = TransactionEvent(
            event_id="bonus_300",
            trade_date=date(2024, 7, 10),
            event_type="STOCK_SPLIT",
            symbol="BANK_A.SZ",
            quantity=Decimal("300"),
            currency="CNY",
            extra={"share_receipt_kind": "bonus_shares"},
        )
        res = replay_branch([bonus_ev], [], opening, market, _make_fork(fork_date=date(2024, 7, 10)))
        pos = res.final_holdings["BANK_A.SZ"]
        self.assertEqual(pos.shares, Decimal("1300"))
        self.assertAlmostEqual(float(pos.shares * pos.avg_cost_raw), 1000 * 19.50, places=4)

        # Missing split_ratio without bonus_shares must raise ValueError (never silently drop shares)
        bad_split = TransactionEvent(
            event_id="bad_split",
            trade_date=date(2024, 7, 10),
            event_type="STOCK_SPLIT",
            symbol="BANK_A.SZ",
            quantity=Decimal("300"),
            currency="CNY",
            extra={},
        )
        with self.assertRaises(ValueError):
            replay_branch([bad_split], [], opening, market, _make_fork(fork_date=date(2024, 7, 10)))

        # Missing dist_symbol/dist_ratio on IN_SPECIE_DISTRIBUTION must raise ValueError
        bad_dist = TransactionEvent(
            event_id="bad_dist",
            trade_date=date(2024, 7, 10),
            event_type="IN_SPECIE_DISTRIBUTION",
            symbol="BANK_A.SZ",
            quantity=Decimal("100"),
            currency="CNY",
            extra={},
        )
        with self.assertRaises(ValueError):
            replay_branch([bad_dist], [], opening, market, _make_fork(fork_date=date(2024, 7, 10)))


    def test_24_basket_proportional_withdrawal_rebalance_band_and_t2_dividend(self) -> None:
        """22. 蓄水池按比例赎回、偏离 ±10% EOD 再平衡、BASKET_T2 分红按目标权重入池不计外部流."""
        market = MarketData(
            prices=[
                PricePoint(date(2025, 1, 1), "510880.SS", Decimal("10"), "CNY"),
                PricePoint(date(2025, 1, 2), "510880.SS", Decimal("20"), "CNY"),  # ETF doubles -> weight drifts to 66.7%
                PricePoint(date(2025, 1, 3), "510880.SS", Decimal("20"), "CNY"),
                PricePoint(date(2025, 1, 1), "MAIN.HK", Decimal("100"), "CNY"),
                PricePoint(date(2025, 1, 2), "MAIN.HK", Decimal("100"), "CNY"),
                PricePoint(date(2025, 1, 3), "MAIN.HK", Decimal("50"), "CNY"),
            ],
            fx_points=[],
        )
        opening = OpeningState(
            as_of=date(2025, 1, 1),
            basket_cash_cny=Decimal("2000000"),  # 100w cash + 100w ETF (100k units @ 10)
            holdings={"MAIN.HK": HoldingPosition("MAIN.HK", Decimal("1000"), Decimal("100"), "CNY", "MAIN_T1")},
        )
        # Day 2: ETF doubles -> 100w cash + 200w ETF = 300w (66.7% ETF > 50% + 10% band) -> rebalances to 150w cash + 150w ETF!
        # Day 3: Deep bear (-50%), withdraw 50w excess from basket -> proportional draw leaves 125w cash + 125w ETF = 250w!
        # Plus a BASKET_T2 dividend of 10w on Day 3 -> deploys 50/50 without distorting TWR!
        events = [
            TransactionEvent(
                event_id="buy_deep",
                trade_date=date(2025, 1, 3),
                event_type="BUY",
                symbol="MAIN.HK",
                track="MAIN_T1",
                quantity=Decimal("10000"),  # 500k CNY
                price=Decimal("50"),
                currency="CNY",
            ),
            TransactionEvent(
                event_id="div_t2",
                trade_date=date(2025, 1, 3),
                event_type="CASH_DIVIDEND",
                symbol=None,
                track="BASKET_T2",
                gross_amount=Decimal("100000"),
                currency="CNY",
            ),
        ]
        pol = RulePolicy(
            policy_id="rebal_50_50",
            name="50/50 Rebalanced",
            basket_floor_cny=Decimal("2000000"),
            basket_ratchet_enabled=True,
            enforce_basket_floor_on_buy=True,
            deep_bear_reflow_dd=Decimal("-0.35"),
            basket_proxy_symbol="510880.SS",
            basket_proxy_currency="CNY",
            basket_proxy_weight=Decimal("0.5"),
            basket_rebalance_band=Decimal("0.10"),
            allow_negative_cash_auto_deposit=False,
        )
        res = replay_branch(events, [], opening, market, _make_fork(fork_date=date(2025, 1, 1), policy=pol))
        self.assertTrue(any(l.rule_code == "BASKET_REBALANCE" for l in res.interventions))
        # Day 3: 300w + 10w T2 div - 50w buy draw = 260w basket
        self.assertAlmostEqual(float(res.snapshots[-1].basket_cny), 2600000.0, places=2)


    def test_25_trading_friction_fx_spread_etf_drag_and_debt_interest(self) -> None:
        """23. 默认交易摩擦 bps、跨币种换汇点差、ETF 年化拖累、负现金归入负债与按日计息."""
        market = MarketData(
            prices=[
                PricePoint(date(2025, 1, 1), "0700.HK", Decimal("100"), "HKD"),
                PricePoint(date(2026, 1, 1), "0700.HK", Decimal("100"), "HKD"),
                PricePoint(date(2025, 1, 1), "3110.HK", Decimal("10"), "HKD"),
                PricePoint(date(2026, 1, 1), "3110.HK", Decimal("10"), "HKD"),
            ],
            fx_points=[FxPoint(date(2025, 1, 1), "HKD_CNY", Decimal("1.0"))],
        )
        # Case A: HK stock buy with fee=0 & default_hk_fee_bps=15 + fx_spread_bps=25 from CNY cash
        opening = OpeningState(
            as_of=date(2025, 1, 1),
            cash={"CNY": Decimal("50000"), "HKD": Decimal("0"), "USD": Decimal("0")},
            basket_cash_cny=Decimal("100000"),
            liabilities={"CNY": Decimal("100000"), "HKD": Decimal("0"), "USD": Decimal("0")},
        )
        buy_ev = TransactionEvent(
            event_id="buy_hk_fric",
            trade_date=date(2025, 1, 1),
            event_type="BUY",
            symbol="0700.HK",
            track="MAIN_T1",
            quantity=Decimal("1000"),  # 100,000 HKD; exceeds 50k CNY -> overdraft!
            price=Decimal("100"),
            currency="HKD",
            fee=Decimal("0"),
        )
        pol = RulePolicy(
            policy_id="fric",
            name="With Friction",
            basket_floor_cny=Decimal("100000"),
            basket_ratchet_enabled=True,
            enforce_basket_floor_on_buy=False,
            allow_negative_cash_auto_deposit=False,
            default_hk_fee_bps=Decimal("15"),
            fx_spread_bps=Decimal("25"),
            basket_proxy_symbol="3110.HK",
            basket_proxy_currency="HKD",
            basket_proxy_weight=Decimal("1.0"),
            basket_proxy_fee_bps=Decimal("5"),
            basket_proxy_annual_drag=Decimal("0.008"),
            debt_annual_interest_rate=Decimal("0.04"),
        )
        # Use enforce_basket_floor_on_buy=True so buy doesn't drain basket, instead creates overdraft in HKD
        pol_ov = RulePolicy(
            policy_id="fric_ov",
            name="With Friction Overdraft",
            basket_floor_cny=Decimal("200000"),
            basket_ratchet_enabled=False,
            enforce_basket_floor_on_buy=False,
            allow_negative_cash_auto_deposit=False,
            default_hk_fee_bps=Decimal("15"),
            fx_spread_bps=Decimal("25"),
            basket_proxy_symbol="3110.HK",
            basket_proxy_currency="HKD",
            basket_proxy_weight=Decimal("1.0"),
            basket_proxy_fee_bps=Decimal("5"),
            basket_proxy_annual_drag=Decimal("0.008"),
            debt_annual_interest_rate=Decimal("0.04"),
        )
        # First test basket drag & fee + debt interest cleanly with no trade
        res_clean = replay_branch([], [], opening, market, _make_fork(fork_date=date(2025, 1, 1), policy=pol_ov))
        d1, d2 = res_clean.snapshots[0], res_clean.snapshots[1]
        # Basket init: 100k * (1 - 0.0005 - 0.0025) = 99,700; after 365d @ 0.8% drag = 99,700 * 0.992 = 98,902.4
        self.assertAlmostEqual(float(d1.basket_cny), 99700.0, places=2)
        self.assertAlmostEqual(float(d2.basket_cny), 99700.0 * 0.992, places=2)
        # Liability: 100k -> 104k after 1 year @ 4%
        self.assertAlmostEqual(float(d2.liabilities_cny), 104000.0, places=2)

        # Now test HK trade fee + FX spread + negative cash moved to liabilities_cny (free_cash_cny >= 0, dry_powder >= 0)
        opening_b = OpeningState(
            as_of=date(2025, 1, 1),
            cash={"CNY": Decimal("50000"), "HKD": Decimal("0"), "USD": Decimal("0")},
            basket_cash_cny=Decimal("0"),
        )
        res_trade = replay_branch([buy_ev], [], opening_b, market, _make_fork(fork_date=date(2025, 1, 1), policy=pol_ov))
        # Fee = 100,000 * 15/10000 = 150 HKD -> total cost = 100,150 HKD.
        # 50,000 CNY covers 50,000 / 1.0025 = 49,875.3117 HKD -> HKD overdraft = 50,274.6883 HKD -> liabilities_cny!
        self.assertEqual(res_trade.executed_events[0].fee, Decimal("150"))
        self.assertEqual(res_trade.snapshots[0].free_cash_cny, Decimal("0"))
        self.assertGreaterEqual(res_trade.snapshots[0].dry_powder_ratio, Decimal("0"))
        self.assertAlmostEqual(float(res_trade.snapshots[0].liabilities_cny), 100150.0 - 50000.0 / 1.0025, places=2)
        # Overdraft accrues 4% interest over 365 days
        self.assertAlmostEqual(
            float(res_trade.snapshots[1].liabilities_cny),
            float(res_trade.snapshots[0].liabilities_cny) * 1.04,
            places=2,
        )


    def test_26_buy_scaling_mode_proportional_and_infer_missing_deposits(self) -> None:
        """24. 等比例缩放买单模式 (proportional) 与统一缺口入金推导 (infer_missing_deposits)."""
        market = MarketData(
            prices=[
                PricePoint(date(2025, 1, 1), "A.HK", Decimal("100"), "CNY"),
                PricePoint(date(2025, 1, 2), "A.HK", Decimal("100"), "CNY"),
                PricePoint(date(2025, 1, 3), "A.HK", Decimal("100"), "CNY"),
                PricePoint(date(2025, 1, 1), "B.HK", Decimal("100"), "CNY"),
                PricePoint(date(2025, 1, 2), "B.HK", Decimal("100"), "CNY"),
                PricePoint(date(2025, 1, 3), "B.HK", Decimal("100"), "CNY"),
            ],
            fx_points=[],
        )
        # Opening has 0 cash, 1000 shares A.HK (100k); Day 1 buys 1000 A.HK (100k gap!)
        opening = OpeningState(
            as_of=date(2025, 1, 1),
            basket_cash_cny=Decimal("200000"),
            holdings={"A.HK": HoldingPosition("A.HK", Decimal("1000"), Decimal("100"), "CNY")},
        )
        events = [
            TransactionEvent(
                event_id="buy_gap",
                trade_date=date(2025, 1, 1),
                event_type="BUY",
                symbol="A.HK",
                track="MAIN_T1",
                quantity=Decimal("1000"),
                price=Decimal("100"),
                currency="CNY",
            ),
            TransactionEvent(
                event_id="sell_half",
                trade_date=date(2025, 1, 2),
                event_type="SELL",
                symbol="A.HK",
                track="MAIN_T1",
                quantity=Decimal("1000"),  # 100k proceeds -> 50% skim = 50k to basket, 50k free cash
                price=Decimal("100"),
                currency="CNY",
            ),
            TransactionEvent(
                event_id="buy_b",
                trade_date=date(2025, 1, 3),
                event_type="BUY",
                symbol="B.HK",
                track="MAIN_T1",
                quantity=Decimal("1000"),  # main buys 1000; skim_50 proportional scales down cleanly
                price=Decimal("100"),
                currency="CNY",
            ),
        ]
        # Step 1: Infer unified missing deposits from main
        inferred = infer_missing_deposits(events, [], opening, market)
        self.assertEqual(len(inferred), 1)
        self.assertEqual(inferred[0].gross_amount, Decimal("100000"))

        unified_events = events + inferred
        forks = [
            _make_fork(
                "main",
                fork_date=date(2025, 1, 1),
                policy=_baseline_policy(
                    basket_floor_cny=Decimal("200000"),
                    allow_negative_cash_auto_deposit=False,
                ),
            ),
            _make_fork(
                "skim_prop",
                fork_date=date(2025, 1, 1),
                policy=RulePolicy(
                    policy_id="skim_prop",
                    name="Skim 50% Proportional",
                    basket_floor_cny=Decimal("200000"),
                    basket_ratchet_enabled=True,
                    enforce_basket_floor_on_buy=True,
                    basket_ratchet_inflow_ratio=Decimal("0.50"),
                    allow_negative_cash_auto_deposit=False,
                    buy_scaling_mode="proportional",
                ),
            ),
        ]
        res = run_forks(unified_events, [], opening, market, forks)
        # Main buys 100% of buy_gap and buy_b with auto_deposit=False!
        self.assertEqual(res["main"].final_holdings["B.HK"].shares, Decimal("1000"))
        # Proportional skim scales buy_b down based on active sleeve ratio (150k / 200k = 0.75 -> 750, then basket floor caps at 50k free cash -> 500)
        self.assertLess(res["skim_prop"].final_holdings["B.HK"].shares, Decimal("1000"))
        self.assertGreater(res["skim_prop"].final_holdings["B.HK"].shares, Decimal("0"))
        self.assertEqual(res["skim_prop"].snapshots[-1].basket_cny, Decimal("250000"))


if __name__ == "__main__":
    unittest.main()
