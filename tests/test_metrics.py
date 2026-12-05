"""Unit tests for decision-replay Module M4 (metrics.py & report.py).


Uses standard-library ``unittest`` (fully compatible with ``pytest``).
"""


from __future__ import annotations


from datetime import date, timedelta
from decimal import Decimal
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


from decision_replay.metrics import (
    build_comparison_summary,
    compute_branch_metrics,
    compute_branch_xirr,
    compute_c_ledger,
    compute_xirr,
    compute_xirr_with_diagnostics,
    summarize_c_ledger_by_category,
    summarize_c_ledger_overall,
)
from decision_replay.report import generate_comparison_html
from decision_replay.schema import (
    BranchResult,
    ReplaySnapshot,
    RuleInterventionLog,
    RulePolicy,
    TransactionEvent,
)




def _make_snapshot(
    snap_date: date,
    *,
    branch_id: str = "main",
    nav_cny: str = "5000000",
    living_pool_cny: str = "1300000",
    basket_cny: str = "2200000",
    basket_high_water_cny: str = "2200000",
    main_equity_cny: str = "1500000",
    free_cash_cny: str = "0",
    liabilities_cny: str = "0",
    net_external_flow_cny: str = "0",
    twr_index: str = "1.0",
    twr_drawdown_pct: str = "0.0",
    main_drawdown_pct: str = "0.0",
    dry_powder_ratio: str = "0.20",
    max_single_weight: str = "0.50",
    alerts_triggered: tuple[str, ...] = (),
) -> ReplaySnapshot:
    return ReplaySnapshot(
        branch_id=branch_id,
        snap_date=snap_date,
        nav_cny=Decimal(nav_cny),
        living_pool_cny=Decimal(living_pool_cny),
        basket_cny=Decimal(basket_cny),
        basket_high_water_cny=Decimal(basket_high_water_cny),
        main_equity_cny=Decimal(main_equity_cny),
        free_cash_cny=Decimal(free_cash_cny),
        liabilities_cny=Decimal(liabilities_cny),
        net_external_flow_cny=Decimal(net_external_flow_cny),
        twr_index=Decimal(twr_index),
        twr_drawdown_pct=Decimal(twr_drawdown_pct),
        main_drawdown_pct=Decimal(main_drawdown_pct),
        dry_powder_ratio=Decimal(dry_powder_ratio),
        max_single_weight=Decimal(max_single_weight),
        alerts_triggered=alerts_triggered,
    )




def _make_branch_result(
    snapshots: list[ReplaySnapshot],
    *,
    branch_id: str = "main",
    name: str = "实盘主线",
    executed_events: list[TransactionEvent] | None = None,
    interventions: list[RuleInterventionLog] | None = None,
    cumulative_net_deposits_cny: str = "0",
) -> BranchResult:
    return BranchResult(
        branch_id=branch_id,
        name=name,
        description=f"{name} 回测分支",
        snapshots=snapshots,
        executed_events=executed_events or [],
        interventions=interventions or [],
        final_holdings={},
        cumulative_net_deposits_cny=Decimal(cumulative_net_deposits_cny),
    )




class TestMetricsAndReport(unittest.TestCase):
    """Comprehensive tests for M4 pain metrics, C-ledger, comparison, and HTML report."""


    def test_01_ulcer_index_and_martin_ratio_exact_hand_calculation(self) -> None:
        """Ulcer Index = sqrt(mean((dd*100)^2)) and Martin Ratio = (cagr*100)/ulcer."""
        d0 = date(2024, 1, 1)
        snaps = [
            _make_snapshot(d0, twr_index="1.00", twr_drawdown_pct="0"),
            _make_snapshot(d0 + timedelta(days=100), twr_index="0.90", twr_drawdown_pct="-0.10"),
            _make_snapshot(d0 + timedelta(days=200), twr_index="0.80", twr_drawdown_pct="-0.20"),
            _make_snapshot(d0 + timedelta(days=365), nav_cny="6000000", twr_index="1.20", twr_drawdown_pct="-0.10"),
        ]
        res = _make_branch_result(snaps)
        m = compute_branch_metrics(res, {}, {}, [s.snap_date for s in snaps], risk_free_rate=Decimal("0"))


        expected_ulcer = math.sqrt((0**2 + (-10) ** 2 + (-20) ** 2 + (-10) ** 2) / 4.0)
        expected_cagr = 0.20
        expected_martin = (expected_cagr * 100.0) / expected_ulcer


        self.assertEqual(m.total_twr_return, Decimal("0.20"))
        self.assertAlmostEqual(float(m.cagr_twr), expected_cagr, places=10)
        self.assertAlmostEqual(float(m.ulcer_index), expected_ulcer, places=10)
        self.assertAlmostEqual(float(m.martin_ratio), expected_martin, places=9)
        self.assertEqual(m.max_drawdown_twr, Decimal("-0.20"))


    def test_02_zero_drawdown_martin_ratio_and_zero_span_cagr(self) -> None:
        """Zero drawdown yields ulcer_index=0 and martin_ratio=0 (no division by zero)."""
        d0 = date(2025, 1, 1)
        snaps = [
            _make_snapshot(d0, twr_index="1.00", twr_drawdown_pct="0"),
            _make_snapshot(d0 + timedelta(days=365), twr_index="1.15", twr_drawdown_pct="0"),
        ]
        res = _make_branch_result(snaps)
        m = compute_branch_metrics(res, {}, {}, [s.snap_date for s in snaps], risk_free_rate=Decimal("0"))
        self.assertEqual(m.ulcer_index, Decimal("0"))
        self.assertEqual(m.martin_ratio, Decimal("0"))
        self.assertEqual(m.max_underwater_days, 0)


        single_res = _make_branch_result([_make_snapshot(d0, twr_index="1.00", twr_drawdown_pct="0")])
        m_single = compute_branch_metrics(single_res, {}, {}, [d0])
        self.assertEqual(m_single.cagr_twr, Decimal("0"))


    def test_03_max_underwater_days_picks_longest_segment(self) -> None:
        """Multiple underwater segments pick the longest calendar-day streak."""
        snaps = [
            _make_snapshot(date(2025, 1, 1), twr_drawdown_pct="0"),
            _make_snapshot(date(2025, 1, 2), twr_drawdown_pct="-0.05"),
            _make_snapshot(date(2025, 1, 5), twr_drawdown_pct="-0.02"),
            _make_snapshot(date(2025, 1, 6), twr_drawdown_pct="0"),
            _make_snapshot(date(2025, 1, 10), twr_drawdown_pct="-0.12"),
            _make_snapshot(date(2025, 1, 18), twr_drawdown_pct="-0.18"),
            _make_snapshot(date(2025, 1, 25), twr_drawdown_pct="-0.03"),
            _make_snapshot(date(2025, 1, 26), twr_drawdown_pct="0"),
            _make_snapshot(date(2025, 2, 1), twr_drawdown_pct="-0.04"),
            _make_snapshot(date(2025, 2, 7), twr_drawdown_pct="-0.08"),
        ]
        res = _make_branch_result(snaps)
        m = compute_branch_metrics(res, {}, {}, [s.snap_date for s in snaps], risk_free_rate=Decimal("0"))
        self.assertEqual(m.max_underwater_days, 16)


    def test_04_dry_powder_during_dd30_when_breached(self) -> None:
        """Filters strictly main_drawdown_pct <= -0.30 for avg and min dry_powder_ratio."""
        d0 = date(2025, 1, 1)
        snaps = [
            _make_snapshot(d0, main_drawdown_pct="-0.10", dry_powder_ratio="0.50"),
            _make_snapshot(d0 + timedelta(days=1), main_drawdown_pct="-0.299", dry_powder_ratio="0.45"),
            _make_snapshot(d0 + timedelta(days=2), main_drawdown_pct="-0.30", dry_powder_ratio="0.24"),
            _make_snapshot(d0 + timedelta(days=3), main_drawdown_pct="-0.38", dry_powder_ratio="0.18"),
            _make_snapshot(d0 + timedelta(days=4), main_drawdown_pct="-0.42", dry_powder_ratio="0.12"),
        ]
        res = _make_branch_result(snaps)
        m = compute_branch_metrics(res, {}, {}, [s.snap_date for s in snaps], risk_free_rate=Decimal("0"))


        self.assertEqual(m.avg_dry_powder_during_dd30, Decimal("0.18"))
        self.assertEqual(m.min_dry_powder_during_dd30, Decimal("0.12"))


    def test_05_dry_powder_during_dd30_returns_none_when_never_breached(self) -> None:
        """When main_drawdown_pct never hits <= -0.30, both dd30 metrics are None."""
        d0 = date(2025, 1, 1)
        snaps = [
            _make_snapshot(d0, main_drawdown_pct="0.00", dry_powder_ratio="0.30"),
            _make_snapshot(d0 + timedelta(days=10), main_drawdown_pct="-0.25", dry_powder_ratio="0.22"),
            _make_snapshot(d0 + timedelta(days=20), main_drawdown_pct="-0.29", dry_powder_ratio="0.20"),
        ]
        res = _make_branch_result(snaps)
        m = compute_branch_metrics(res, {}, {}, [s.snap_date for s in snaps], risk_free_rate=Decimal("0"))


        self.assertIsNone(m.avg_dry_powder_during_dd30)
        self.assertIsNone(m.min_dry_powder_during_dd30)


    def test_06_c_ledger_sell_right_vs_sell_early_and_default_reason(self) -> None:
        """C-ledger positive when stock falls after sell, negative when stock rises; default reason='未分类'."""
        sell_d = date(2024, 1, 10)
        eval_d = sell_d + timedelta(days=365)
        events = [
            TransactionEvent(
                event_id="EV_SELL_RIGHT",
                trade_date=sell_d,
                event_type="SELL",
                symbol="600519.SS",
                quantity=Decimal("1000"),
                price=Decimal("100"),
                currency="CNY",
                sell_reason_cat="估值过高",
            ),
            TransactionEvent(
                event_id="EV_SELL_EARLY",
                trade_date=sell_d,
                event_type="SELL",
                symbol="000858.SZ",
                quantity=Decimal("500"),
                price=Decimal("50"),
                currency="CNY",
                sell_reason_cat=None,
            ),
            TransactionEvent(
                event_id="EV_BUY_IGNORE",
                trade_date=sell_d,
                event_type="BUY",
                symbol="600519.SS",
                quantity=Decimal("100"),
                price=Decimal("90"),
                currency="CNY",
            ),
        ]
        price_lookup = {
            (eval_d, "600519.SS"): Decimal("70"),
            (eval_d, "000858.SZ"): Decimal("80"),
        }
        rows = compute_c_ledger(events, price_lookup, {}, [sell_d, eval_d], horizon_days=365)
        self.assertEqual(len(rows), 2)
        by_id = {r.event_id: r for r in rows}


        r_right = by_id["EV_SELL_RIGHT"]
        self.assertEqual(r_right.net_effect_cny, Decimal("30000"))
        self.assertEqual(r_right.price_change_pct, Decimal("-0.30"))
        self.assertEqual(r_right.sell_reason_cat, "估值过高")
        self.assertFalse(r_right.is_partial_horizon)
        self.assertEqual(r_right.horizon_days, 365)


        r_early = by_id["EV_SELL_EARLY"]
        self.assertEqual(r_early.net_effect_cny, Decimal("-15000"))
        self.assertEqual(r_early.price_change_pct, Decimal("0.60"))
        self.assertEqual(r_early.sell_reason_cat, "未分类")
        self.assertFalse(r_early.is_partial_horizon)


    def test_07_c_ledger_partial_horizon_and_hkd_to_cny_fx(self) -> None:
        """Partial horizon (<365d) clamps to latest available date and converts HKD -> CNY via fx_lookup."""
        sell_d = date(2025, 6, 1)
        latest_d = date(2025, 9, 9)
        ev = TransactionEvent(
            event_id="EV_HKD_PARTIAL",
            trade_date=sell_d,
            event_type="SELL",
            symbol="0700.HK",
            quantity=Decimal("200"),
            price=Decimal("400"),
            currency="HKD",
            sell_reason_cat="仓位再平衡",
        )
        price_lookup = {(latest_d, "0700.HK"): Decimal("450")}
        fx_lookup = {(latest_d - timedelta(days=2), "HKD_CNY"): Decimal("0.92")}


        rows = compute_c_ledger([ev], price_lookup, fx_lookup, [sell_d, latest_d], horizon_days=365)
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertTrue(row.is_partial_horizon)
        self.assertEqual(row.eval_date, latest_d)
        self.assertEqual(row.horizon_days, 100)
        self.assertEqual(row.net_effect_cny, Decimal("-9200.00"))
        self.assertEqual(row.price_change_pct, Decimal("0.125"))
        self.assertEqual(row.currency, "HKD")


    def test_08_floor_breaches_alerts_interventions_and_net_profit(self) -> None:
        """Verify living_pool/basket floor breaches, alert counts, intervention count, and net profit."""
        d0 = date(2025, 1, 1)
        snaps = [
            _make_snapshot(
                d0,
                nav_cny="4000000",
                living_pool_cny="1150000",
                basket_cny="2100000",
                alerts_triggered=("LIVING_POOL_FLOOR",),
            ),
            _make_snapshot(
                d0 + timedelta(days=30),
                nav_cny="4500000",
                living_pool_cny="1250000",
                basket_cny="1900000",
                alerts_triggered=("BASKET_FLOOR", "MAIN_DD_40"),
            ),
            _make_snapshot(
                d0 + timedelta(days=60),
                nav_cny="5200000",
                living_pool_cny="1100000",
                basket_cny="1800000",
                alerts_triggered=("LIVING_POOL_FLOOR",),
            ),
        ]
        interventions = [
            RuleInterventionLog(
                snap_date=d0 + timedelta(days=30),
                branch_id="fork_a",
                event_id="EV_1",
                rule_code="BASKET_FLOOR_LOCK",
                action_taken="BLOCK_BUY",
                symbol="0700.HK",
                amount_cny=Decimal("300000"),
                detail="篮子低于200万底线，拦截加仓",
            )
        ]
        res = _make_branch_result(
            snaps,
            branch_id="fork_a",
            name="铁律分支",
            interventions=interventions,
            cumulative_net_deposits_cny="500000",
        )
        m = compute_branch_metrics(res, {}, {}, [s.snap_date for s in snaps])


        self.assertEqual(m.net_profit_cny, Decimal("700000"))
        self.assertEqual(m.living_pool_breach_days, 2)
        self.assertEqual(m.basket_floor_breach_days, 2)
        self.assertEqual(m.alert_counts, {"BASKET_FLOOR": 1, "LIVING_POOL_FLOOR": 2, "MAIN_DD_40": 1})
        self.assertEqual(m.intervention_count, 1)


    def test_09_build_comparison_summary_deltas_relative_to_main(self) -> None:
        """Verify all delta fields relative to baseline_id='main'."""
        d0 = date(2024, 1, 1)
        d1 = date(2024, 7, 1)
        d2 = date(2024, 12, 31)


        snaps_main = [
            _make_snapshot(d0, branch_id="main", nav_cny="5000000", twr_index="1.00", twr_drawdown_pct="0", main_drawdown_pct="0", dry_powder_ratio="0.20"),
            _make_snapshot(d1, branch_id="main", nav_cny="3500000", twr_index="0.70", twr_drawdown_pct="-0.30", main_drawdown_pct="-0.35", dry_powder_ratio="0.10"),
            _make_snapshot(d2, branch_id="main", nav_cny="5500000", twr_index="1.10", twr_drawdown_pct="-0.10", main_drawdown_pct="-0.10", dry_powder_ratio="0.15"),
        ]
        snaps_fork = [
            _make_snapshot(d0, branch_id="fork_ratchet", nav_cny="5000000", twr_index="1.00", twr_drawdown_pct="0", main_drawdown_pct="0", dry_powder_ratio="0.20"),
            _make_snapshot(d1, branch_id="fork_ratchet", nav_cny="4250000", twr_index="0.85", twr_drawdown_pct="-0.15", main_drawdown_pct="-0.35", dry_powder_ratio="0.25"),
            _make_snapshot(d2, branch_id="fork_ratchet", nav_cny="6000000", twr_index="1.20", twr_drawdown_pct="0", main_drawdown_pct="0", dry_powder_ratio="0.22"),
        ]
        m_main = compute_branch_metrics(_make_branch_result(snaps_main, branch_id="main", name="实盘"), {}, {}, [d0, d1, d2])
        m_fork = compute_branch_metrics(_make_branch_result(snaps_fork, branch_id="fork_ratchet", name="棘轮铁律"), {}, {}, [d0, d1, d2])


        summary = build_comparison_summary([m_fork, m_main], baseline_id="main")
        self.assertEqual(len(summary), 2)
        self.assertTrue(summary[0]["is_baseline"])
        self.assertEqual(summary[0]["branch_id"], "main")
        self.assertEqual(summary[0]["delta_nav_cny"], Decimal("0"))


        fork_row = summary[1]
        self.assertFalse(fork_row["is_baseline"])
        self.assertEqual(fork_row["delta_nav_cny"], Decimal("500000"))
        self.assertEqual(fork_row["delta_twr_return"], Decimal("0.10"))
        self.assertEqual(fork_row["max_drawdown_improvement"], Decimal("0.15"))
        self.assertGreater(fork_row["ulcer_index_reduction"], Decimal("0"))
        self.assertEqual(fork_row["delta_underwater_days"], 1 - ((d2 - d1).days + 1))
        self.assertEqual(fork_row["delta_avg_dry_powder_dd30"], Decimal("0.15"))


    def test_10_summarize_c_ledger_by_category(self) -> None:
        """Category subtotals aggregate trade counts, win rate, and net_effect_cny accurately."""
        sell_d = date(2024, 1, 1)
        eval_d = date(2024, 12, 31)
        events = [
            TransactionEvent(event_id="E1", trade_date=sell_d, event_type="SELL", symbol="A", quantity=Decimal("100"), price=Decimal("10"), currency="CNY", sell_reason_cat="基本面恶化"),
            TransactionEvent(event_id="E2", trade_date=sell_d, event_type="SELL", symbol="B", quantity=Decimal("100"), price=Decimal("10"), currency="CNY", sell_reason_cat="基本面恶化"),
            TransactionEvent(event_id="E3", trade_date=sell_d, event_type="SELL", symbol="C", quantity=Decimal("100"), price=Decimal("10"), currency="CNY", sell_reason_cat=None),
        ]
        prices = {
            (eval_d, "A"): Decimal("6"),
            (eval_d, "B"): Decimal("12"),
            (eval_d, "C"): Decimal("15"),
        }
        rows = compute_c_ledger(events, prices, {}, [sell_d, eval_d], horizon_days=365)
        cats = {item["sell_reason_cat"]: item for item in summarize_c_ledger_by_category(rows)}
        self.assertEqual(cats["基本面恶化"]["trade_count"], 2)
        self.assertEqual(cats["基本面恶化"]["saved_count"], 1)
        self.assertEqual(cats["基本面恶化"]["missed_count"], 1)
        self.assertEqual(cats["基本面恶化"]["net_effect_cny"], Decimal("200"))
        self.assertEqual(cats["未分类"]["net_effect_cny"], Decimal("-500"))


    def test_11_generate_comparison_html_valid_with_4_charts_and_tables(self) -> None:
        """Generated HTML is valid, non-empty, and includes all 4 chart divs and Chinese sections."""
        d0 = date(2024, 1, 1)
        d1 = date(2024, 7, 1)
        d2 = d0 + timedelta(days=365)
        dates = [d0, d1, d2]


        sell_ev = TransactionEvent(
            event_id="SELL_001",
            trade_date=d0,
            event_type="SELL",
            symbol="0700.HK",
            quantity=Decimal("500"),
            price=Decimal("320"),
            currency="HKD",
            sell_reason_cat="情绪恐慌",
        )
        prices = {(d2, "0700.HK"): Decimal("410")}
        fx = {(d2, "HKD_CNY"): Decimal("0.92")}


        res_main = _make_branch_result(
            [
                _make_snapshot(d0, branch_id="main", nav_cny="5000000", twr_index="1.00", twr_drawdown_pct="0", main_drawdown_pct="0", dry_powder_ratio="0.20"),
                _make_snapshot(d1, branch_id="main", nav_cny="3800000", twr_index="0.76", twr_drawdown_pct="-0.24", main_drawdown_pct="-0.35", dry_powder_ratio="0.12"),
                _make_snapshot(d2, branch_id="main", nav_cny="5400000", twr_index="1.08", twr_drawdown_pct="-0.05", main_drawdown_pct="-0.08", dry_powder_ratio="0.18"),
            ],
            branch_id="main",
            name="实盘主线",
            executed_events=[sell_ev],
        )
        res_fork = _make_branch_result(
            [
                _make_snapshot(d0, branch_id="fork_1", nav_cny="5000000", twr_index="1.00", twr_drawdown_pct="0", main_drawdown_pct="0", dry_powder_ratio="0.20"),
                _make_snapshot(d1, branch_id="fork_1", nav_cny="4400000", twr_index="0.88", twr_drawdown_pct="-0.12", main_drawdown_pct="-0.35", dry_powder_ratio="0.26"),
                _make_snapshot(d2, branch_id="fork_1", nav_cny="6100000", twr_index="1.22", twr_drawdown_pct="0", main_drawdown_pct="0", dry_powder_ratio="0.24"),
            ],
            branch_id="fork_1",
            name="不卖腾讯分支",
            interventions=[
                RuleInterventionLog(
                    snap_date=d0,
                    branch_id="fork_1",
                    event_id="SELL_001",
                    rule_code="SKIP_PANIC_SELL",
                    action_taken="SKIP_EVENT",
                    symbol="0700.HK",
                    amount_cny=Decimal("147200"),
                    detail="拦截情绪恐慌卖出",
                )
            ],
        )


        m_main = compute_branch_metrics(res_main, prices, fx, dates)
        m_fork = compute_branch_metrics(res_fork, prices, fx, dates)
        self.assertEqual(len(m_main.c_ledger_rows), 1)


        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "report.html"
            returned = generate_comparison_html(
                results={"main": res_main, "fork_1": res_fork},
                metrics={"main": m_main, "fork_1": m_fork},
                output_path=out_path,
                include_plotlyjs="cdn",
            )
            self.assertEqual(returned, out_path)
            self.assertTrue(out_path.exists())
            content = out_path.read_text(encoding="utf-8")
            self.assertGreater(len(content), 5000)


            for div_id in (
                'id="chart-twr-index"',
                'id="chart-nav-structure"',
                'id="chart-underwater"',
                'id="chart-dry-powder"',
            ):
                self.assertIn(div_id, content)


            for expected_text in (
                "核心指标对比卡片与总对比表",
                "平行宇宙 TWR 净值指数对比图",
                "绝对总净值（CNY）与三层资金结构堆叠图",
                "水下回撤面积图",
                "大跌期可用弹药占比",
                "规则干预逐笔差异归因表",
                "卖出纪律 C 账",
                "按卖出原因分类小计",
                "SKIP_PANIC_SELL",
                "情绪恐慌",
                "生活池底线",
                "篮子底线",
                "强制复核警戒线",
            ):
                self.assertIn(expected_text, content)


    def test_12_generate_comparison_html_missing_plotly_clear_error(self) -> None:
        """Missing plotly dependency raises a clear, actionable ImportError."""
        d0 = date(2025, 1, 1)
        res = _make_branch_result([_make_snapshot(d0)])
        m = compute_branch_metrics(res, {}, {}, [d0])


        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "no_plotly.html"
            with patch.dict(
                sys.modules,
                {"plotly": None, "plotly.graph_objects": None, "plotly.io": None},
            ):
                with self.assertRaises(ImportError) as ctx:
                    generate_comparison_html({"main": res}, {"main": m}, out_path)
            self.assertIn("plotly", str(ctx.exception).lower())
            self.assertIn("pip install plotly", str(ctx.exception))

    def test_13_compute_xirr_exact_annualized(self) -> None:
        """Exact 1-year +20% and multi-cashflow XIRR match analytical values."""
        r1 = compute_xirr([(date(2024, 1, 1), Decimal("-100000")), (date(2024, 12, 31), Decimal("120000"))])
        self.assertIsNotNone(r1)
        self.assertAlmostEqual(float(r1), 0.20, places=4)
        r_multi = compute_xirr([
            (date(2025, 1, 1), Decimal("-100")),
            (date(2025, 7, 2), Decimal("-100")),
            (date(2026, 1, 1), Decimal("229.5445115")),
        ])
        self.assertIsNotNone(r_multi)
        self.assertAlmostEqual(float(r_multi), 0.20, places=3)

    def test_14_compute_xirr_edge_cases_and_branch_xirr(self) -> None:
        """All-positive or single cashflow returns None; compute_branch_xirr works."""
        self.assertIsNone(compute_xirr([(date(2025, 1, 1), Decimal("100"))]))
        self.assertIsNone(compute_xirr([(date(2025, 1, 1), Decimal("100")), (date(2026, 1, 1), Decimal("200"))]))
        snaps = [
            _make_snapshot(date(2025, 1, 1), nav_cny=Decimal("1000000"), net_external_flow_cny=Decimal("1000000")),
            _make_snapshot(date(2026, 1, 1), nav_cny=Decimal("1150000"), net_external_flow_cny=Decimal("0")),
        ]
        br = _make_branch_result(snaps, cumulative_net_deposits_cny=Decimal("1000000"))
        xr = compute_branch_xirr(br)
        self.assertIsNotNone(xr)
        self.assertAlmostEqual(float(xr), 0.15, places=4)

    def test_15_martin_ratio_default_risk_free_rate_2pct(self) -> None:
        """Default Martin Ratio deducts 2% risk-free rate: (cagr - 0.02) * 100 / ulcer."""
        d0 = date(2024, 1, 1)
        snaps = [
            _make_snapshot(d0, twr_index="1.00", twr_drawdown_pct="0"),
            _make_snapshot(d0 + timedelta(days=100), twr_index="0.90", twr_drawdown_pct="-0.10"),
            _make_snapshot(d0 + timedelta(days=200), twr_index="0.80", twr_drawdown_pct="-0.20"),
            _make_snapshot(d0 + timedelta(days=365), nav_cny="6000000", twr_index="1.20", twr_drawdown_pct="-0.10"),
        ]
        res = _make_branch_result(snaps)
        m = compute_branch_metrics(res, {}, {}, [s.snap_date for s in snaps])
        expected_ulcer = math.sqrt((0**2 + (-10) ** 2 + (-20) ** 2 + (-10) ** 2) / 4.0)
        expected_martin = ((0.20 - 0.02) * 100.0) / expected_ulcer
        self.assertAlmostEqual(float(m.martin_ratio), expected_martin, places=9)

    def test_16_c_ledger_dual_fx_and_dividend_split_adjustment(self) -> None:
        """C-ledger uses dual-date FX and adj_factor/corporate_actions to eliminate fake ex-div gains."""
        sell_d = date(2025, 6, 1)
        div_d = date(2025, 6, 12)
        eval_d = date(2026, 6, 1)
        sell_ev = TransactionEvent(
            event_id="sell_div_co",
            trade_date=sell_d,
            event_type="SELL",
            symbol="DIV_CO.HK",
            quantity=Decimal("1000"),
            price=Decimal("20"),
            currency="HKD",
            sell_reason_cat="减仓",
        )
        # Raw price drops 20 -> 18 solely due to 2 HKD dividend (0% true price change), while HKD falls 0.95 -> 0.90
        prices = {(sell_d, "DIV_CO.HK"): Decimal("20"), (eval_d, "DIV_CO.HK"): Decimal("18")}
        fx = {(sell_d, "HKD_CNY"): Decimal("0.95"), (eval_d, "HKD_CNY"): Decimal("0.90")}
        # Via corporate_actions: eval_price_adj = 18 + 2 = 20
        div_ca = [
            TransactionEvent(
                event_id="div1",
                trade_date=div_d,
                event_type="CASH_DIVIDEND",
                symbol="DIV_CO.HK",
                price=Decimal("2"),
                currency="HKD",
            )
        ]
        rows_ca = compute_c_ledger([sell_ev], prices, fx, [sell_d, eval_d], corporate_actions=div_ca)
        self.assertEqual(len(rows_ca), 1)
        # Sell CNY = 1000 * 20 * 0.95 = 19,000; Eval CNY = 1000 * 20 * 0.90 = 18,000 -> +1,000 pure FX gain!
        self.assertEqual(rows_ca[0].eval_price_adj, Decimal("20"))
        self.assertEqual(rows_ca[0].net_effect_cny, Decimal("1000.00"))
        self.assertEqual(rows_ca[0].price_change_pct, Decimal("0"))

        # Via adj_factor_lookup: adj_eval / adj_sell = 20 / 18
        adj_lookup = {
            (sell_d, "DIV_CO.HK"): Decimal("0.90"),
            (eval_d, "DIV_CO.HK"): Decimal("1.00"),
        }
        rows_adj = compute_c_ledger([sell_ev], prices, fx, [sell_d, eval_d], adj_factor_lookup=adj_lookup)
        self.assertAlmostEqual(float(rows_adj[0].eval_price_adj), 20.0, places=6)
        self.assertAlmostEqual(float(rows_adj[0].net_effect_cny), 1000.0, places=4)

    def test_17_c_ledger_dedup_and_hedge_rate_breaks_churn_illusion(self) -> None:
        """High-frequency round-tripping cannot triple-count C-ledger after FIFO net-sell deduplication."""
        d1, d2, d3, d4, d5 = date(2025, 1, 1), date(2025, 1, 5), date(2025, 1, 10), date(2025, 1, 15), date(2025, 1, 20)
        d_eval = date(2026, 1, 1)
        events = [
            TransactionEvent("s1", d1, "SELL", "TECH_A.HK", quantity=Decimal("10000"), price=Decimal("50"), currency="CNY"),
            TransactionEvent("b1", d2, "BUY", "TECH_A.HK", quantity=Decimal("10000"), price=Decimal("50"), currency="CNY"),
            TransactionEvent("s2", d3, "SELL", "TECH_A.HK", quantity=Decimal("10000"), price=Decimal("50"), currency="CNY"),
            TransactionEvent("b2", d4, "BUY", "TECH_A.HK", quantity=Decimal("10000"), price=Decimal("50"), currency="CNY"),
            TransactionEvent("s3", d5, "SELL", "TECH_A.HK", quantity=Decimal("10000"), price=Decimal("50"), currency="CNY"),
        ]
        prices = {(d_eval, "TECH_A.HK"): Decimal("30")}
        rows = compute_c_ledger(events, prices, {}, [d1, d_eval], horizon_days=365)
        overall = summarize_c_ledger_overall(rows, executed_events=events)
        # Naive gross sum = 3 * 200k = 600k on 1.5M sell notional (40% hedge rate)
        self.assertEqual(overall["total_sell_cny"], Decimal("1500000"))
        self.assertEqual(overall["gross_net_effect_cny"], Decimal("600000"))
        self.assertEqual(overall["avg_hedge_rate"], Decimal("0.4"))
        # Deduped net-sell effect = ONLY 200k (the final un-rebought 10k shares)!
        self.assertEqual(overall["dedup_net_effect_cny"], Decimal("200000"))
        self.assertEqual(overall["reentry_adjusted_effect_cny"], Decimal("200000"))
        self.assertAlmostEqual(float(overall["rebought_notional_ratio"]), 2.0 / 3.0, places=6)

    def test_18_xirr_fine_grid_and_multi_root_diagnostics(self) -> None:
        """Fine-grid XIRR detects multiple roots for sign-flipping cashflows (10% and 20%)."""
        # -100 + 230/(1+r) - 132/(1+r)^2 = 0  =>  r = 0.10 and r = 0.20 (exact 365-day spacing)
        d0 = date(2025, 1, 1)
        cfs = [
            (d0, Decimal("-100")),
            (d0 + timedelta(days=365), Decimal("230")),
            (d0 + timedelta(days=730), Decimal("-132")),
        ]
        selected, roots, has_multi = compute_xirr_with_diagnostics(cfs)
        self.assertTrue(has_multi)
        self.assertEqual(len(roots), 2)
        self.assertAlmostEqual(float(roots[0]), 0.10, places=2)
        self.assertAlmostEqual(float(roots[1]), 0.20, places=2)
        self.assertAlmostEqual(float(selected), 0.10, places=2)

    def test_19_policy_driven_floors_in_metrics_and_report(self) -> None:
        """Metrics and HTML report read floors from RulePolicy instead of hardcoded 1.2M / 2.0M."""
        d0 = date(2025, 1, 1)
        snaps = [_make_snapshot(d0, living_pool_cny="600000", basket_cny="900000")]
        pol = RulePolicy(
            policy_id="custom_floor",
            name="Custom Floor",
            living_pool_floor_cny=Decimal("500000"),
            basket_floor_cny=Decimal("1000000"),
            main_dd_review_alert=Decimal("-0.35"),
        )
        res = _make_branch_result(snaps)
        m = compute_branch_metrics(res, {}, {}, [d0], policy=pol)
        self.assertEqual(m.living_pool_breach_days, 0)
        self.assertEqual(m.basket_floor_breach_days, 1)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "custom_floor.html"
            generate_comparison_html({"main": res}, {"main": m}, out_path, policy=pol)
            html_text = out_path.read_text(encoding="utf-8")
            self.assertIn("¥500,000", html_text)
            self.assertIn("¥1,000,000", html_text)
            self.assertIn("-35%", html_text)


if __name__ == "__main__":
    unittest.main()
