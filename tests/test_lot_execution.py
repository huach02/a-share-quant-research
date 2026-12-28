from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from lot_execution import allocate_leftover, reserve_entry_budget, restore_entry_funding
from portfolio import skip_costly_maintenance
from trading_costs import TradingCosts


class LotExecutionTest(unittest.TestCase):
    def setUp(self):
        self.day = pd.Timestamp("2026-01-05")
        self.costs = TradingCosts(2.5, 5, 5)

    def test_recovered_order_is_an_integer_lot_and_reserves_its_minimum_fee(self):
        wanted = np.array([60.0, 40.0, 0.0])
        funded = np.array([30.0, 0.0, 0.0])
        lots = np.array([30.0, 40.0, 3.0])
        buy, fees = allocate_leftover(wanted, funded, lots, 84.0, self.costs, self.day)
        np.testing.assert_allclose(buy, [30, 40, 0])
        np.testing.assert_allclose(fees, self.costs.fees(buy, self.day))
        self.assertLessEqual(buy.sum() + fees.sum(), 84.0)
        self.assertEqual(float(funded[1]), 0.0)

    def test_bounded_extra_lot_must_improve_error_and_respect_hard_room(self):
        wanted = np.array([60.0, 35.0, 70.0])
        initial = np.zeros(3)
        lots = np.full(3, 100.0)
        buy, _ = allocate_leftover(wanted, initial, lots, 300.0, self.costs, self.day,
                                   room=np.array([100.0, 100.0, 98.0]), wiggle=80.0)
        np.testing.assert_allclose(buy, [100, 0, 0])

    def test_minimum_fee_prevents_an_otherwise_affordable_lot(self):
        buy, _ = allocate_leftover(np.array([100.0]), np.array([0.0]), np.array([100.0]), 104.99,
                                   self.costs, self.day)
        self.assertEqual(buy[0], 0.0)

    def test_fee_threshold_ignores_entry_and_liquidation_orders(self):
        orders = pd.Series({"entry": 1000.0, "exit": 1000.0, "small": 1000.0, "large": 5000.0})
        fees = pd.Series(5.0, index=orders.index)
        maintenance = pd.Series({"entry": False, "exit": False, "small": True, "large": True})
        expected = orders.copy()
        expected["small"] = 0
        pd.testing.assert_series_equal(skip_costly_maintenance(orders, fees, maintenance, 35), expected)

    def test_entry_priority_can_fund_a_full_lot_under_cash_constraint(self):
        buys, fees = reserve_entry_budget(np.array([200.0, 100.0]), 110.0, np.full(2, 100.0),
                                          np.array([False, True]), self.costs, self.day)
        np.testing.assert_allclose(buys, [0, 100])
        self.assertLessEqual(buys.sum() + fees.sum(), 110)

    def test_restore_releases_only_required_lowest_fee_rate_sales(self):
        planned = pd.Series({"held_a": 1000.0, "held_b": 2000.0, "held_c": 500.0})
        accepted = pd.Series({"held_a": 0.0, "held_b": 0.0, "held_c": 500.0})
        fees = pd.Series({"held_a": 8.0, "held_b": 12.0, "held_c": 6.0})
        sales, charges = restore_entry_funding(planned, accepted, fees, 300, 2000)
        self.assertEqual(sales.to_dict(), {"held_a": 0.0, "held_b": 2000.0, "held_c": 500.0})
        self.assertEqual(charges["held_a"], 0.0)
        self.assertEqual(accepted["held_b"], 0.0)
