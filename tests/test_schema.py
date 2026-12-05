import unittest
from datetime import date
from decimal import Decimal

from decision_replay.schema import (
    BranchResult,
    DecisionFork,
    FxPoint,
    HoldingPosition,
    OpeningState,
    PricePoint,
    ReplaySnapshot,
    RuleInterventionLog,
    RulePolicy,
    TransactionEvent,
)


class TestSchemaRoundTrip(unittest.TestCase):
    def test_transaction_roundtrip(self):
        ev = TransactionEvent(
            event_id="evt-001",
            trade_date=date(2026, 5, 19),
            event_type="BUY",
            symbol="0700.HK",
            ticker_raw="Demo Equity",
            track="MAIN_T1",
            quantity=Decimal("1000"),
            price=Decimal("55.0"),
            currency="HKD",
            fee=Decimal("88.5"),
            gross_amount=Decimal("55000"),
            fx_to_cny=Decimal("0.92"),
            discipline_tag="comply",
            belief_refs=("BEL-016",),
            note="test",
            extra={"source": "notion"},
        )
        restored = TransactionEvent.from_dict(ev.to_dict())
        self.assertEqual(ev, restored)

    def test_branch_result_roundtrip(self):
        snap = ReplaySnapshot(
            branch_id="main",
            snap_date=date(2026, 5, 19),
            nav_cny=Decimal("5000000"),
            living_pool_cny=Decimal("1200000"),
            basket_cny=Decimal("2000000"),
            basket_high_water_cny=Decimal("2000000"),
            main_equity_cny=Decimal("1800000"),
            free_cash_cny=Decimal("0"),
            liabilities_cny=Decimal("0"),
            net_external_flow_cny=Decimal("0"),
            twr_index=Decimal("1.0"),
            twr_drawdown_pct=Decimal("0"),
            main_drawdown_pct=Decimal("0"),
            dry_powder_ratio=Decimal("0"),
            max_single_weight=Decimal("0.36"),
            alerts_triggered=("BEL001_OK",),
        )
        fork = DecisionFork(
            fork_id="fork-basket",
            name="Strict Basket",
            description="Lock 2M floor",
            fork_date=date(2025, 1, 1),
            policy=RulePolicy(policy_id="p1", name="Strict", basket_ratchet_enabled=True),
        )
        self.assertEqual(fork, DecisionFork.from_dict(fork.to_dict()))
        br = BranchResult(
            branch_id="main",
            name="Actual",
            description="baseline",
            snapshots=[snap],
            executed_events=[],
            interventions=[
                RuleInterventionLog(
                    snap_date=date(2026, 5, 19),
                    branch_id="main",
                    event_id="evt-001",
                    rule_code="BEL008",
                    action_taken="LOG",
                    symbol="0700.HK",
                    amount_cny=Decimal("50600"),
                    detail="ok",
                )
            ],
            final_holdings={
                "0700.HK": HoldingPosition("0700.HK", Decimal("1000"), Decimal("55"), "HKD")
            },
            cumulative_net_deposits_cny=Decimal("5000000"),
        )
        br2 = BranchResult.from_dict(br.to_dict())
        self.assertEqual(br.snapshots, br2.snapshots)
        self.assertEqual(br.final_holdings, br2.final_holdings)
        self.assertEqual(PricePoint(date(2026, 5, 19), "0700.HK", Decimal("55"), "HKD"),
                         PricePoint.from_dict(PricePoint(date(2026, 5, 19), "0700.HK", Decimal("55"), "HKD").to_dict()))
        self.assertEqual(FxPoint(date(2026, 5, 19), "HKD_CNY", Decimal("0.92")),
                         FxPoint.from_dict(FxPoint(date(2026, 5, 19), "HKD_CNY", Decimal("0.92")).to_dict()))
        os1 = OpeningState(as_of=date(2025, 1, 1), living_pool_cny=Decimal("1200000"))
        self.assertEqual(os1.to_dict(), OpeningState.from_dict(os1.to_dict()).to_dict())

    def test_v11_rule_policy_roundtrip_and_v10_compat(self):
        pol = RulePolicy(
            policy_id="v11_full",
            name="v1.1 Full Friction",
            basket_rebalance_band=Decimal("0.10"),
            default_hk_fee_bps=Decimal("15"),
            default_cn_fee_bps=Decimal("8"),
            default_us_fee_bps=Decimal("5"),
            fx_spread_bps=Decimal("25"),
            basket_proxy_fee_bps=Decimal("5"),
            basket_proxy_annual_drag=Decimal("0.008"),
            debt_annual_interest_rate=Decimal("0.04"),
            buy_scaling_mode="proportional",
        )
        restored = RulePolicy.from_dict(pol.to_dict())
        self.assertEqual(pol, restored)

        legacy_dict = {"policy_id": "v10", "name": "Legacy"}
        legacy = RulePolicy.from_dict(legacy_dict)
        self.assertIsNone(legacy.basket_rebalance_band)
        self.assertEqual(legacy.default_hk_fee_bps, Decimal("0"))
        self.assertEqual(legacy.fx_spread_bps, Decimal("0"))
        self.assertEqual(legacy.buy_scaling_mode, "truncate")


if __name__ == "__main__":
    unittest.main()
