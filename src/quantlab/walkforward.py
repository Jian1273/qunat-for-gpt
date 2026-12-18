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
    end_dates: pd.DatetimeIndex,
) -> pd.Series:
    """Build equity path with an initial mark and returns indexed by period end."""
    if len(returns) != len(end_dates):
        raise ValueError("收益序列与区间结束日期数量不一致。")
    values = np.concatenate(
        [[float(initial_capital)], float(initial_capital) * (1.0 + returns).cumprod().to_numpy()]
    )
    index = pd.DatetimeIndex([anchor_date, *end_dates])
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
    only the preceding train window. Signals calculated at each close are applied
    at the next open; OOS returns are marked at the following open and stitched
    into one continuous path. Position and turnover history remain continuous
    across parameter-update boundaries.
    """
    bars = normalize_ohlcv(data)
    if train_size < 30 or test_size < 2:
        raise ValueError("train_size 至少为 30，test_size 至少为 2。")
    if len(bars) < train_size + test_size + 1:
        raise ValueError("样本长度不足，至少需要 train_size + test_size + 1 根日线。")
    if initial_capital <= 0:
        raise ValueError("初始资金必须大于 0。")
    if commission_bps < 0 or slippage_bps < 0:
        raise ValueError("手续费和滑点不能为负数。")
    if objective not in {"sharpe", "sortino", "cagr"}:
        raise ValueError("objective 仅支持 sharpe、sortino 或 cagr。")

    candidates = _parameter_candidates(param_grid or {})
    target = pd.Series(np.nan, index=bars.index, dtype=float, name="target_exposure")
    fold_records: list[dict[str, object]] = []
    test_start_dates: list[pd.Timestamp] = []

    for test_start in range(train_size, len(bars) - test_size, test_size):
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

        # The close signal immediately before the first test open is part of the
        # training context and determines the first OOS position.
        context = bars.iloc[train_start:test_end]
        context_signal = generate_signal(context, strategy, best_params)
        decision_dates = bars.index[test_start - 1 : test_end]
        target.loc[decision_dates] = context_signal.reindex(decision_dates).to_numpy()
        test_start_dates.extend(test_index.tolist())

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

    oos_start_index = pd.DatetimeIndex(test_start_dates)
    start_positions = bars.index.get_indexer(oos_start_index)
    if (start_positions < 0).any() or (start_positions + 1 >= len(bars)).any():
        raise ValueError("OOS 样本缺少下一交易日开盘价，无法计算完整持有收益。")
    oos_end_index = bars.index[start_positions + 1]
    oos_returns = stitched.returns.reindex(oos_end_index).rename("oos_return")
    oos_positions = stitched.positions.reindex(oos_start_index).rename("position")
    oos_equity = _equity_with_anchor(
        oos_returns,
        initial_capital,
        oos_start_index[0],
        oos_end_index,
    )

    benchmark_returns = (
        bars["open"].pct_change(fill_method=None).reindex(oos_end_index)
    ).rename("benchmark_return")
    benchmark_equity = _equity_with_anchor(
        benchmark_returns,
        initial_capital,
        oos_start_index[0],
        oos_end_index,
    ).rename("benchmark_equity")

    records = pd.DataFrame(fold_records)
    for row_index, row in records.iterrows():
        fold_starts = bars.loc[
            (bars.index >= pd.Timestamp(row["test_start"]))
            & (bars.index <= pd.Timestamp(row["test_end"]))
        ].index
        fold_positions = bars.index.get_indexer(fold_starts)
        fold_end_dates = bars.index[fold_positions + 1]
        fold_returns = oos_returns.reindex(fold_end_dates)
        fold_equity = _equity_with_anchor(
            fold_returns,
            initial_capital,
            fold_starts[0],
            fold_end_dates,
        )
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
        target_exposure=target.reindex(oos_start_index).rename("target_exposure"),
        metrics=performance_metrics(oos_equity, oos_returns),
        benchmark_metrics=performance_metrics(benchmark_equity, benchmark_returns),
    )
