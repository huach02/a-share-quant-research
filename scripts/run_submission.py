"""Compatibility entry point for the historical monthly backtest command."""
from download_panel import ROOT
from run_monthly_backtest import main


if __name__ == "__main__":
    main(output=ROOT / "reports/local/submission")
