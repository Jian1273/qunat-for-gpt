import pandas as pd
import pytest

from quantlab.data import make_demo_data
from quantlab.diagnostics import cost_sensitivity_analysis


def test_cost_sensitivity_reports_expected_scenarios_and_penalizes_costs():
    data = make_demo_data(periods=120, seed=31)
    signal = pd.Series([0.0, 1.0] * 60, index=data.index)

    result = cost_sensitivity_analysis(
        data,
        signal,
        commission_bps=10,
        slippage_bps=5,
        multipliers=[0, 1, 2],
    )

    assert list(result.index) == [0.0, 1.0, 2.0]
    assert result.loc[0.0, "commission_bps"] == 0
    assert result.loc[1.0, "commission_bps"] == 10
    assert result.loc[2.0, "slippage_bps"] == 10
    assert result.loc[2.0, "total_return"] <= result.loc[1.0, "total_return"]
    assert result.loc[1.0, "total_return"] <= result.loc[0.0, "total_return"]


def test_cost_sensitivity_rejects_empty_negative_and_duplicate_scenarios():
    data = make_demo_data(periods=40)
    signal = pd.Series(1.0, index=data.index)

    with pytest.raises(ValueError, match="至少需要一个"):
        cost_sensitivity_analysis(data, signal, multipliers=[])
    with pytest.raises(ValueError, match="非负"):
        cost_sensitivity_analysis(data, signal, multipliers=[0, -1])
    with pytest.raises(ValueError, match="不能重复"):
        cost_sensitivity_analysis(data, signal, multipliers=[1, 1])
