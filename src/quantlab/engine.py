"""Vectorized daily backtest engine with next-bar execution and trading costs."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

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
    """Backtest a target-exposure series; decisions execute at the next bar.

    A signal computed after close t is shifted to the next bar and is active from
    that bar's open. It earns the open-to-next-open return, so an overnight gap
    before the entry open is never credited to the new position. Turnover costs
    are charged on the bar where the shifted position changes. The model is
    long-only and does not model borrow, funding, intraday fills, or market impact.
    """
    bars = normalize_ohlcv(data)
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

    aligned_signal = signal.reindex(bars.index).ffill().fillna(0.0).clip(0.0, 1.0)
    positions = aligned_signal.shift(1).fillna(0.0).rename("position")
    price_returns = (
        bars["open"].shift(-1).div(bars["open"]).sub(1.0).fillna(0.0)
    )
    turnover = positions.diff().abs()
    turnover.iloc[0] = abs(float(positions.iloc[0]))
    cost_rate = (commission_bps + slippage_bps) / 10_000.0
    costs = turnover * cost_rate
    net_returns = (positions * price_returns - costs).rename("strategy_return")

    equity = (1.0 + net_returns).cumprod() * float(initial_capital)
    equity.name = "strategy_equity"
    benchmark_returns = price_returns
    benchmark = (1.0 + benchmark_returns).cumprod() * float(initial_capital)
    benchmark.name = "buy_hold_equity"
    drawdown = (equity / equity.cummax() - 1.0).rename("drawdown")
    metrics = performance_metrics(equity, net_returns)
    metrics["benchmark_return"] = float((1.0 + benchmark_returns).prod() - 1.0)
    metrics["exposure"] = float(positions.mean())
    metrics["turnover"] = float(turnover.sum())
    trade_count = int(((positions > 0) & (positions.shift(1).fillna(0) <= 0)).sum())

    return BacktestResult(
        equity=equity,
        benchmark=benchmark,
        returns=net_returns,
        positions=positions,
        turnover=turnover,
        drawdown=drawdown,
        metrics=metrics,
        trade_count=trade_count,
    )
