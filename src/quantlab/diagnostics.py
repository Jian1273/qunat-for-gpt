"""Research diagnostics for execution-cost robustness."""

from __future__ import annotations

from collections.abc import Sequence
from math import isfinite

import pandas as pd

from quantlab.engine import run_backtest

DEFAULT_COST_MULTIPLIERS: tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0)


def cost_sensitivity_analysis(
    data: pd.DataFrame,
    signal: pd.Series,
    commission_bps: float = 5.0,
    slippage_bps: float = 2.0,
    initial_capital: float = 100_000.0,
    multipliers: Sequence[float] = DEFAULT_COST_MULTIPLIERS,
) -> pd.DataFrame:
    """Re-run a fixed signal under increasingly conservative cost assumptions.

    A multiplier scales both one-way commission and slippage. The signal and
    execution convention remain unchanged across scenarios, so the table
    isolates sensitivity to the assumed transaction-cost budget.
    """
    try:
        scenarios = [float(value) for value in multipliers]
    except (TypeError, ValueError) as exc:
        raise ValueError("成本压力测试倍数必须是有限的非负数值。") from exc
    if not scenarios:
        raise ValueError("至少需要一个成本压力测试情景。")
    if any(not isfinite(value) or value < 0 for value in scenarios):
        raise ValueError("成本压力测试倍数必须是有限的非负数值。")
    if len(set(scenarios)) != len(scenarios):
        raise ValueError("成本压力测试倍数不能重复。")

    records: list[dict[str, float | int]] = []
    for multiple in scenarios:
        result = run_backtest(
            data,
            signal,
            initial_capital=initial_capital,
            commission_bps=float(commission_bps) * multiple,
            slippage_bps=float(slippage_bps) * multiple,
        )
        metrics = result.metrics
        records.append(
            {
                "cost_multiple": multiple,
                "commission_bps": float(commission_bps) * multiple,
                "slippage_bps": float(slippage_bps) * multiple,
                "total_return": metrics["total_return"],
                "cagr": metrics["cagr"],
                "sharpe": metrics["sharpe"],
                "max_drawdown": metrics["max_drawdown"],
                "profit_factor": metrics["profit_factor"],
                "turnover": metrics["turnover"],
                "trade_count": result.trade_count,
            }
        )

    table = pd.DataFrame.from_records(records).set_index("cost_multiple")
    table.index.name = "cost_multiple"
    return table
