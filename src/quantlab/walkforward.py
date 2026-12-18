"""Rolling walk-forward parameter selection with stitched out-of-sample returns."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import product
from math import isfinite

import numpy as np
import pandas as pd

from quantlab.data import normalize_ohlcv
from quantlab.engine import run_backtest
from quantlab.metrics import performance_metrics
from quantlab.strategies import generate_signal


@dataclass(frozen=True)
class WalkForwardResult:
    """Out-of-sample portfolio path and fold-by-fold research record."""

    folds: pd.DataFrame
    returns: pd.Series
    equity: pd.Series
    benchmark_equity: pd.Series
    positions: pd.Series
    target_exposure: pd.Series
    metrics: dict[str, float]
    benchmark_metrics: dict[str, float]


def _parameter_candidates(
    param_grid: dict[str, Sequence[float | int]],
) -> list[dict[str, float | int]]:
    if not param_grid:
        return [{}]
    keys = list(param_grid)
    values = [list(param_grid[key]) for key in keys]
    if any(not candidates for candidates in values):
        raise ValueError("参数网格中的每个参数都必须至少提供一个候选值。")
    return [dict(zip(keys, combo, strict=True)) for combo in product(*values)]


def _equity_with_anchor(
    returns: pd.Series,
    initial_capital: float,
    anchor_date: pd.Timestamp,
) -> pd.Series:
    values = np.concatenate(
        [[float(initial_capital)], float(initial_capital) * (1.0 + returns).cumprod().to_numpy()]
    )
    index = pd.DatetimeIndex([anchor_date, *returns.index])
    return pd.Series(values, index=index, name="equity")


def run_walk_forward(
    data: pd.DataFrame,
    strategy: str,
    param_grid: dict[str, Sequence[float | int]] | None = None,
    train_size: int = 252,
    test_size: int = 63,
    initial_capital: float = 100_000.0,
    commission_bps: float = 5.0,
    slippage_bps: float = 2.0,
    objective: str = "sharpe",
) -> WalkForwardResult:
    """Select parameters on each rolling train window and trade the next test window.

    Test windows are adjacent and non-overlapping. Parameters are selected using
    only the preceding train window. The selected strategy's close-time target
    exposure is recalculated through the test window, shifted one bar by the
    common backtest engine, and stitched into a single position path. This keeps
    turnover costs at parameter-change boundaries instead of resetting each fold.

    The engine uses next-open to next-open returns from OHLC bars; it remains a
    daily research approximation and does not model opening-auction fills,
    intraday execution, or market impact.
    """
    bars = normalize_ohlcv(data)
    if train_size < 30 or test_size < 2:
        raise ValueError("train_size 至少为 30，test_size 至少为 2。")
    if len(bars) < train_size + test_size:
        raise ValueError("样本长度不足，至少需要 train_size + test_size 根日线。")
    if initial_capital <= 0:
        raise ValueError("初始资金必须大于 0。")
    if commission_bps < 0 or slippage_bps < 0:
        raise ValueError("手续费和滑点不能为负数。")
    if objective not in {"sharpe", "sortino", "cagr"}:
        raise ValueError("objective 仅支持 sharpe、sortino 或 cagr。")

    candidates = _parameter_candidates(param_grid or {})
    target = pd.Series(np.nan, index=bars.index, dtype=float, name="target_exposure")
    fold_records: list[dict[str, object]] = []
    test_dates: list[pd.Timestamp] = []

    for test_start in range(train_size, len(bars) - test_size + 1, test_size):
        train_start = test_start - train_size
        test_end = test_start + test_size
        train = bars.iloc[train_start:test_start]
        test_index = bars.index[test_start:test_end]

        best_params: dict[str, float | int] | None = None
        best_score = -float("inf")

        for params in candidates:
            try:
                train_signal = generate_signal(train, strategy, params)
                train_result = run_backtest(
                    train,
                    train_signal,
                    initial_capital=initial_capital,
                    commission_bps=commission_bps,
                    slippage_bps=slippage_bps,
                )
                score = float(train_result.metrics[objective])
            except (ValueError, KeyError, TypeError):
                continue

            if isfinite(score) and (best_params is None or score > best_score):
                best_score = score
                best_params = params

        if best_params is None:
            raise ValueError("当前训练窗口没有有效参数组合，请检查策略和参数网格。")

        # Include the entire train context plus the test window. The signal at
        # the final train bar is the decision used for the first test-bar return.
        context = bars.iloc[train_start:test_end]
        context_signal = generate_signal(context, strategy, best_params)
        decision_dates = bars.index[test_start - 1 : test_end]
        target.loc[decision_dates] = context_signal.reindex(decision_dates).to_numpy()
        test_dates.extend(test_index.tolist())

        fold_records.append(
            {
                "train_start": train.index[0].date().isoformat(),
                "train_end": train.index[-1].date().isoformat(),
                "test_start": test_index[0].date().isoformat(),
                "test_end": test_index[-1].date().isoformat(),
                "best_params": best_params.copy(),
                "train_score": best_score,
            }
        )

    stitched = run_backtest(
        bars,
        target,
        initial_capital=initial_capital,
        commission_bps=commission_bps,
        slippage_bps=slippage_bps,
    )

    oos_index = pd.DatetimeIndex(test_dates)
    oos_returns = stitched.returns.reindex(oos_index).rename("oos_return")
    oos_positions = stitched.positions.reindex(oos_index).rename("position")
    oos_equity = _equity_with_anchor(
        oos_returns,
        initial_capital,
        bars.index[bars.index.get_loc(oos_index[0]) - 1],
    )

    benchmark_returns = (
        bars["open"].shift(-1).div(bars["open"]).sub(1.0).fillna(0.0).reindex(oos_index)
    )
    benchmark_equity = _equity_with_anchor(
        benchmark_returns,
        initial_capital,
        bars.index[bars.index.get_loc(oos_index[0]) - 1],
    ).rename("benchmark_equity")

    records = pd.DataFrame(fold_records)
    for row_index, row in records.iterrows():
        fold_index = bars.loc[
            (bars.index >= pd.Timestamp(row["test_start"]))
            & (bars.index <= pd.Timestamp(row["test_end"]))
        ].index
        fold_returns = oos_returns.reindex(fold_index)
        anchor = bars.index[bars.index.get_loc(fold_index[0]) - 1]
        fold_equity = _equity_with_anchor(fold_returns, initial_capital, anchor)
        fold_metrics = performance_metrics(fold_equity, fold_returns)
        records.loc[row_index, "test_return"] = fold_metrics["total_return"]
        records.loc[row_index, "test_sharpe"] = fold_metrics["sharpe"]
        records.loc[row_index, "test_max_drawdown"] = fold_metrics["max_drawdown"]

    return WalkForwardResult(
        folds=records,
        returns=oos_returns,
        equity=oos_equity,
        benchmark_equity=benchmark_equity,
        positions=oos_positions,
        target_exposure=target.reindex(oos_index).rename("target_exposure"),
        metrics=performance_metrics(oos_equity, oos_returns),
        benchmark_metrics=performance_metrics(benchmark_equity, benchmark_returns),
    )
