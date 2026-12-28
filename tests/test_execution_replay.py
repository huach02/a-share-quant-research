from pathlib import Path
import sys
import unittest

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from execution_replay import replay_batch
from portfolio import select_weights
from trading_costs import TradingCosts


class ExecutionReplayTest(unittest.TestCase):
    def setUp(self):
        self.date = pd.Timestamp("2026-01-05")
        self.orders = pd.DataFrame({"code": ["A", "B"], "quantity": [5.0, -5.0],
                                    "previous_close": [100.0, 100.0], "available_cash": [0.0, 0.0]})
        self.cost = TradingCosts(commission_bps=0.0, minimum_commission=0.0, slippage_bps=0.0)

    def quotes(self, opening, later, deadline):
        data = {"previous": 100.0, "first": 101.0, "cutoff": deadline, "open_vwap": opening, "later_vwap": later,
                "open_volume": 1000.0, "later_volume": 1000.0,
                "open_low": opening - 1, "open_high": opening + 1,
                "later_low": later - 1, "later_high": later + 1}
        return pd.DataFrame([data], index=[self.date])

    def test_buy_only_delay_leaves_sell_in_opening_window(self):
        panel = {"A": self.quotes(101, 98, 99), "B": self.quotes(99, 97, 96)}
        panel["B"].at[self.date, "first"] = 99.0
        replay = replay_batch(self.orders, panel, self.date, self.cost, "buy_gap").set_index("code")
        self.assertEqual(replay.at["A", "slot"], "later")
        self.assertEqual(replay.at["B", "slot"], "open")
        self.assertAlmostEqual(replay.at["A", "executed"], 5.0)
        self.assertAlmostEqual(replay.at["A", "filled_cost"], -15.0 + 490.0 * .00001)

    def test_cash_unavailable_until_sales_and_missed_cost_is_signed(self):
        panel = {"A": self.quotes(100, 100, 105), "B": self.quotes(98, 98, 95)}
        panel["B"].at[self.date, "first"] = 99.0
        panel["B"].at[self.date, "open_volume"] = 0.0
        replay = replay_batch(self.orders, panel, self.date, self.cost, "open").set_index("code")
        self.assertEqual(replay["executed"].abs().sum(), 0)
        self.assertAlmostEqual(replay.at["A", "missed_cost"], 20.0)
        self.assertAlmostEqual(replay.at["B", "missed_cost"], 20.0)

    def test_minute_entry_filter_keeps_incumbent_and_skips_weak_new_name(self):
        scores = pd.Series({"A": 4, "B": 3, "C": 2})
        weights = select_weights(scores, {"B": 1}, size=2, retain_rank=2, eligible_entries={"C"})
        self.assertEqual(list(weights.index), ["B", "C"])

    def test_rounding_removes_sub_lot_orders_and_caps_cash(self):
        panel = {"A": self.quotes(100, 99, 101), "B": self.quotes(100, 99, 101)}
        orders = self.orders.copy()
        orders["quantity"] = [275.0, 80.0]
        orders["available_cash"] = 10_100.0
        result = replay_batch(orders, panel, self.date, self.cost, "open", participation=1, lot_size=100).set_index("code")
        self.assertEqual(result.at["A", "quantity"], 200)
        self.assertEqual(result.at["A", "executed"], 100)
        self.assertEqual(result.at["B", "quantity"], 0)


if __name__ == "__main__":
    unittest.main()
