from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from fundamental_allocation import combine_accounts
from fundamental_features import available_table, one_quarter, standardized_surprise, trailing
from run_fundamental_transfer import train_month


class AccountingTimingTest(unittest.TestCase):
    def test_availability_and_ttm_for_cumulative_quarterly_statements(self):
        reports = pd.DataFrame({"quarter": pd.PeriodIndex(["2021Q1", "2021Q2", "2021Q4", "2022Q1", "2022Q2", "2022Q2"], freq="Q"),
                                "NOTICE_DATE": pd.to_datetime(["2021-04-10", "2021-08-20", "2022-03-20", "2022-04-20",
                                                              "2022-08-18", "2022-10-10"]),
                                "amount": [10, 25, 60, 15, 36, 50]})
        quarter = pd.Period("2022Q2", freq="Q")
        self.assertNotIn(quarter, available_table(reports, pd.Timestamp("2022-08-17")).index)
        as_known = available_table(reports, pd.Timestamp("2022-08-30"))
        self.assertEqual(trailing(as_known, quarter, "amount"), 71.0)
        self.assertEqual(one_quarter(as_known, quarter, "amount"), 21.0)
        self.assertEqual(trailing(available_table(reports, pd.Timestamp("2022-10-12")), quarter, "amount"), 85.0)

    def test_model_uses_only_completed_hold_periods(self):
        dates = pd.date_range("2021-01-01", periods=13, freq="MS")
        exits = dates + pd.offsets.MonthBegin()
        panel = pd.DataFrame({"execution": dates, "exit": exits, "core": np.arange(13),
                              "cash": .5, "gross": 0.0, "earnings": .1, "target": np.arange(13) * .01})
        known, last = train_month(panel, pd.Timestamp("2022-01-10"))
        panel.loc[panel["exit"].gt(last), "target"] = 99.0
        unchanged, _ = train_month(panel, pd.Timestamp("2022-01-10"))
        self.assertEqual(last, pd.Timestamp("2022-01-01"))
        np.testing.assert_allclose(known.coef_, unchanged.coef_)

    def test_standardized_surprise_uses_prior_quarters_only(self):
        index = pd.period_range("2019Q1", "2022Q4", freq="Q")
        reported = pd.DataFrame({"PARENT_NETPROFIT": np.arange(1, len(index) + 1, dtype=float) ** 2}, index=index)
        quarter = pd.Period("2022Q3", freq="Q")
        before = standardized_surprise(reported, quarter, 30)
        reported.loc[quarter:, "PARENT_NETPROFIT"] *= 100
        self.assertTrue(np.isfinite(before))
        self.assertEqual(before, standardized_surprise(reported, quarter, 30))

    def test_combined_accounts_track_actual_capital_without_transfers(self):
        dates = pd.date_range("2021-01-04", periods=2)
        common = {"cash_weight": 0.0, "gross_turnover": 0.0, "blocked_orders": 0}
        large = pd.DataFrame({"nav": [150.0, 300.0], "return": [.50, 1], **common}, index=dates)
        mid = pd.DataFrame({"nav": [100.0, 50.0], "return": [0, -.50], **common}, index=dates)
        merged = combine_accounts(large, mid)
        np.testing.assert_allclose(merged["nav"], [250, 350])
        np.testing.assert_allclose(merged["return"], [.25, .40])


if __name__ == "__main__":
    unittest.main()
