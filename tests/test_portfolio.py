from pathlib import Path
import sys
import unittest

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from portfolio import select_weights, simulate


class PortfolioTest(unittest.TestCase):
    def setUp(self):
        self.days = pd.to_datetime(["2025-01-02", "2025-01-03", "2025-01-06", "2025-01-07"])
        self.config = {"opening_gap_guard": .095, "target_names": 1, "retain_rank": 1}

    def bars(self, open_price, close):
        return pd.DataFrame({"open": open_price, "close": close, "volume": 100}, index=self.days)

    def test_limit_proxy_blocks_trade_and_cost_uses_traded_notional(self):
        bars = {"A": self.bars([100, 110, 106, 106], [100, 106, 106, 106])}
        signals = {day: pd.Series({"A": 1.0}) for day in self.days[1:3]}
        event = ("A", "B", pd.Timestamp("2026-01-01"), 1.0)
        daily, trades = simulate(bars, signals, self.config, event, bps=50)
        self.assertEqual(daily.loc[self.days[1], "blocked_orders"], 1)
        self.assertEqual(daily.loc[self.days[1], "nav"], 1.0)
        self.assertAlmostEqual(daily.loc[self.days[2], "nav"], 1 / 1.005)
        self.assertEqual(len(trades), 1)
        self.assertAlmostEqual(trades.iloc[0]["fee"], .005 / 1.005)

    def test_conversion_replaces_units_at_first_successor_quote(self):
        bars = {"A": self.bars([10, 10, None, None], [10, 10, None, None]),
                "B": self.bars([9, 9, 9, 9], [9, 9, 9, 9])}
        event = ("A", "B", self.days[3], 1.25)
        daily, trades = simulate(bars, {self.days[1]: pd.Series({"A": 1.0})}, self.config, event, bps=0)
        self.assertAlmostEqual(daily.loc[self.days[2], "nav"], 1.0)
        self.assertAlmostEqual(daily.loc[self.days[3], "nav"], 1.125)
        self.assertEqual(list(trades["action"]), ["buy", "conversion"])

    def test_existing_position_remains_within_buffer(self):
        scores = pd.Series({"A": 2, "B": 1, "C": 0})
        held = pd.Series({"B": 0.1, "C": 0.2})
        selected = select_weights(scores, held, size=1, retain_rank=2)
        self.assertEqual(list(selected.index), ["B"])

    def test_entry_filter_preserves_held_names_and_prefers_allowed_entries(self):
        scores = pd.Series({"A": 4, "B": 3, "C": 2, "D": 1})
        held = pd.Series({"B": .2})
        selected = select_weights(scores, held, size=2, retain_rank=3, eligible_entries={"D"})
        self.assertEqual(list(selected.index), ["B", "D"])

    def test_sizing_changes_orders_without_changing_names_or_gross_budget(self):
        bars = {code: self.bars([10] * 4, [10] * 4) for code in "ABC"}
        config = {**self.config, "target_names": 2, "retain_rank": 2}
        day = self.days[1]
        scores = pd.Series({"A": 3, "B": 2, "C": 1})
        sizing = {day: pd.Series({"A": 3, "B": 1, "C": 500})}
        daily, trades = simulate(bars, {day: scores}, config, None, 0, sizing=sizing, initial_cash=100)
        orders = trades.set_index("code")["notional"]
        self.assertEqual(set(orders.index), {"A", "B"})
        self.assertAlmostEqual(orders.loc["A"], 62.5)
        self.assertAlmostEqual(orders.loc["B"], 37.5)
        self.assertAlmostEqual(daily.loc[day, "cash_weight"], 0)

    def test_lot_values_round_orders_and_leave_residual_cash(self):
        bars = {code: self.bars([10] * 4, [10] * 4) for code in "ABC"}
        day = self.days[1]
        scores = pd.Series({"A": 3, "B": 2, "C": 1})
        lots = pd.DataFrame({"A": [36.0], "B": [21.0], "C": [80.0]}, index=[day])
        config = {**self.config, "target_names": 2, "retain_rank": 2}
        daily, trades = simulate(bars, {day: scores}, config, None, 0, lot_values=lots, initial_cash=100)
        self.assertEqual(trades.set_index("code")["notional"].to_dict(), {"A": 36.0, "B": 42.0})
        self.assertAlmostEqual(daily.loc[day, "cash_weight"], .22)


if __name__ == "__main__":
    unittest.main()
