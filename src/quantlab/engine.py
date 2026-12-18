"""Single-asset daily backtest engine with next-open execution and trading costs."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import numpy as np
import pandas as pd

from quantlab.data import normalize_ohlcv
from quantlab.metrics import performance_metrics


@dataclass(frozen=True)
class BacktestResult:
    equity: pd.Series
    benchmark: pd.Series
    returns: pd.Series
    positions: pd.Series
    turnover: pd.Series
    drawdown: pd.Series
    metrics: dict[str, float]
    trade_count: int


def run_backtest(
    data: pd.DataFrame,
    signal: pd.Series,
    initial_capital: float = 100_000.0,
    commission_bps: float = 5.0,
    slippage_bps: float = 2.0,
) -> BacktestResult:
    """Backtest a target exposure series; decisions execute at the next bar open.

    Signals are computed after close t. The shifted target exposure is active at
    open t+1 and earns the open-to-next-open return. The final open has no
    forward price in the sample, so its not-yet-measurable holding period is
    excluded from positions, turnover, and performance. Returns are indexed by
    their ending date; positions and turnover are indexed by execution date.
    Trading costs are charged at the start of each holding interval, before
    that interval's market return is applied.
    """
    bars = normalize_ohlcv(data)
    if len(bars) < 2:
        raise ValueError("回测至少需要两根有效日线。")
    if not isfinite(initial_capital) or initial_capital <= 0:
        raise ValueError("初始资金必须是有限且大于 0 的数值。")
    if (
        not isfinite(commission_bps)
        or not isfinite(slippage_bps)
        or commission_bps < 0
        or slippage_bps < 0
    ):
        raise ValueError("手续费和滑点必须是有限且非负数值。")
    if commission_bps + slippage_bps >= 10_000:
        raise ValueError("手续费与滑点之和必须小于 10000 bps。")
    if signal is None or not isinstance(signal, pd.Series):
        raise ValueError("signal 必须是 pandas Series。")
    if not signal.index.is_unique:
        raise ValueError("signal 索引不能包含重复日期。")

    numeric_signal = pd.to_numeric(signal, errors="raise")
    observed_signal = numeric_signal.dropna().to_numpy(dtype=float)
    if not np.isfinite(observed_signal).all():
        raise ValueError("signal 不能包含正无穷或负无穷。")
    if ((observed_signal < 0.0) | (observed_signal > 1.0)).any():
        raise ValueError("当前单资产引擎只支持 0 到 1 的多头目标仓位。")

    aligned_signal = numeric_signal.reindex(bars.index).ffill().fillna(0.0)
    all_positions = aligned_signal.shift(1).fillna(0.0).rename("position")
    all_turnover = all_positions.diff().abs()
    all_turnover.iloc[0] = abs(float(all_positions.iloc[0]))

    # Each position is held from open[t] to open[t+1]. The last row has no
    # observable forward return and is intentionally omitted from performance.
    positions = all_positions.iloc[:-1].rename("position")
    turnover = all_turnover.iloc[:-1].rename("turnover")
    market_returns = bars["open"].pct_change(fill_method=None).iloc[1:]
    cost_rate = (commission_bps + slippage_bps) / 10_000.0
    cost_fraction = turnover.to_numpy() * cost_rate
    gross_returns = positions.to_numpy() * market_returns.to_numpy()
    # Costs are paid at the execution open. Apply them multiplicatively before
    # the subsequent holding-period return, matching the portfolio engine.
    net_returns = (1.0 - cost_fraction) * (1.0 + gross_returns) - 1.0
    returns = pd.Series(
        net_returns,
        index=market_returns.index,
        name="strategy_return",
        dtype=float,
    )

    equity_values = np.concatenate(
        [[float(initial_capital)], float(initial_capital) * (1.0 + returns).cumprod().to_numpy()]
    )
    equity = pd.Series(equity_values, index=bars.index, name="strategy_equity")

    benchmark_returns = market_returns.rename("benchmark_return")
    benchmark_values = np.concatenate(
        [[float(initial_capital)], float(initial_capital) * (1.0 + benchmark_returns).cumprod().to_numpy()]
    )
    benchmark = pd.Series(benchmark_values, index=bars.index, name="buy_hold_equity")
    drawdown = (equity / equity.cummax() - 1.0).rename("drawdown")

    metrics = performance_metrics(equity, returns)
    metrics["benchmark_return"] = float((1.0 + benchmark_returns).prod() - 1.0)
    metrics["exposure"] = float(positions.mean()) if not positions.empty else 0.0
    metrics["turnover"] = float(turnover.sum())
    trade_count = int(
        ((positions > 0) & (positions.shift(1).fillna(0) <= 0)).sum()
    )

    return BacktestResult(
        equity=equity,
        benchmark=benchmark,
        returns=returns,
        positions=positions,
        turnover=turnover,
        drawdown=drawdown,
        metrics=metrics,
        trade_count=trade_count,
    )
