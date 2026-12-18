import numpy as np
import pandas as pd

from quantlab.metrics import performance_metrics
from quantlab.risk import risk_summary


def test_flat_equity_has_zero_return_and_drawdown():
    index = pd.bdate_range("2023-01-01", periods=10)
    equity = pd.Series(100.0, index=index)
    returns = pd.Series(0.0, index=index)
    metrics = performance_metrics(equity, returns)
    assert metrics["total_return"] == 0
    assert metrics["max_drawdown"] == 0


def test_historical_var_and_cvar_are_non_negative():
    returns = pd.Series(np.array([0.01, -0.01, 0.02, -0.04, 0.005, -0.02]))
    risk = risk_summary(returns, confidence=0.90)
    assert risk["var"] >= 0
    assert risk["cvar"] >= risk["var"]
