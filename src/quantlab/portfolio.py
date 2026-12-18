"""Long-only, unlevered multi-asset portfolio backtesting."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from quantlab.metrics import performance_metrics


@dataclass(frozen=True)
class PortfolioResult:
    equity: pd.Series
    benchmark: pd.Series
    returns: pd.Series
    weights: pd.DataFrame
    target_weights: pd.DataFrame
    turnover: pd.Series
    drawdown: pd.Series
    metrics: dict[str, float]
    trade_count: int


def _normalize_prices(prices: pd.DataFrame) -> pd.DataFrame:
    if prices is None or prices.empty:
        raise ValueError("价格矩阵为空。")
    frame = prices.copy()
    frame.columns = [str(column).strip() for column in frame.columns]
    if frame.columns.has_duplicates:
        raise ValueError("价格矩阵不能包含重复的资产列。")
    frame.index = pd.to_datetime(frame.index, errors="coerce")
    frame = frame.loc[~frame.index.isna()].sort_index()
    frame = frame[~frame.index.duplicated(keep="last")]
    if frame.index.tz is not None:
        frame.index = frame.index.tz_convert(None)
    frame = frame.apply(pd.to_numeric, errors="coerce")
    if frame.empty or frame.shape[1] == 0 or len(frame) < 2:
        raise ValueError("价格矩阵至少需要两个日期和一个资产。")
    if frame.isna().any().any() or not np.isfinite(frame.to_numpy()).all():
        raise ValueError("价格矩阵包含缺失值或非有限数值，请先对齐交易日并清洗数据。")
    if (frame <= 0).any().any():
        raise ValueError("所有资产价格都必须大于 0。")
    frame.index.name = "date"
    return frame.astype(float)


def run_portfolio_backtest(
    prices: pd.DataFrame,
    target_weights: pd.DataFrame,
    initial_capital: float = 100_000.0,
    commission_bps: float = 5.0,
    slippage_bps: float = 2.0,
) -> PortfolioResult:
    """Backtest target asset weights with next-bar execution and turnover costs.

    Weights are long-only and total exposure may not exceed 100%; residual capital
    remains in cash with zero return. Target weights decided at close t become
    active for the next close-to-close return period. Missing weight dates are
    forward-filled, then initialized to zero. The benchmark is equal-weight
    buy-and-hold (initial equal dollar allocation, weights drift naturally).
    """
    price_frame = _normalize_prices(prices)
    if initial_capital <= 0:
        raise ValueError("初始资金必须大于 0。")
    if commission_bps < 0 or slippage_bps < 0:
        raise ValueError("手续费和滑点不能为负数。")
    if target_weights is None or target_weights.empty:
        raise ValueError("目标权重矩阵为空。")

    desired = target_weights.copy()
    desired.columns = [str(column).strip() for column in desired.columns]
    if desired.columns.has_duplicates:
        raise ValueError("目标权重矩阵不能包含重复的资产列。")
    unknown_assets = set(desired.columns) - set(price_frame.columns)
    if unknown_assets:
        raise ValueError(f"权重中包含价格矩阵没有的资产: {sorted(unknown_assets)}")

    desired.index = pd.to_datetime(desired.index, errors="coerce")
    desired = desired.loc[~desired.index.isna()].sort_index()
    desired = desired[~desired.index.duplicated(keep="last")]
    if desired.index.tz is not None:
        desired.index = desired.index.tz_convert(None)
    desired = desired.apply(pd.to_numeric, errors="raise")
    aligned_index = desired.index.union(price_frame.index).sort_values()
    desired = (
        desired.reindex(index=aligned_index, columns=price_frame.columns)
        .ffill()
        .reindex(price_frame.index)
        .fillna(0.0)
    )

    values = desired.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("目标权重包含非有限数值。")
    if (desired < -1e-10).any().any():
        raise ValueError("当前组合引擎只支持非负权重，不支持做空。")
    if (desired.sum(axis=1) > 1.0 + 1e-8).any():
        raise ValueError("组合总权重不能超过 100%，当前版本不支持杠杆。")
    desired = desired.clip(lower=0.0).rename_axis("date")

    positions = desired.shift(1).fillna(0.0)
    positions.columns.name = "asset"
    asset_returns = price_frame.pct_change(fill_method=None).fillna(0.0)
    turnover = positions.diff().abs().sum(axis=1)
    turnover.iloc[0] = float(positions.iloc[0].abs().sum())

    cost_rate = (commission_bps + slippage_bps) / 10_000.0
    net_returns = ((positions * asset_returns).sum(axis=1) - turnover * cost_rate).rename(
        "portfolio_return"
    )
    equity = ((1.0 + net_returns).cumprod() * float(initial_capital)).rename("portfolio_equity")

    # Equal-dollar buy-and-hold benchmark; asset weights drift with relative returns.
    benchmark = (
        price_frame.div(price_frame.iloc[0]).mean(axis=1) * float(initial_capital)
    ).rename("equal_weight_buy_hold")
    drawdown = (equity / equity.cummax() - 1.0).rename("drawdown")
    metrics = performance_metrics(equity, net_returns)
    metrics["benchmark_return"] = float(benchmark.iloc[-1] / benchmark.iloc[0] - 1.0)
    metrics["average_exposure"] = float(positions.sum(axis=1).mean())
    metrics["cumulative_turnover"] = float(turnover.sum())

    prior_positions = positions.shift(1).fillna(0.0)
    entries = ((positions > 0) & (prior_positions <= 0)).to_numpy().sum()
    exits = ((positions <= 0) & (prior_positions > 0)).to_numpy().sum()

    return PortfolioResult(
        equity=equity,
        benchmark=benchmark,
        returns=net_returns,
        weights=positions,
        target_weights=desired,
        turnover=turnover.rename("turnover"),
        drawdown=drawdown,
        metrics=metrics,
        trade_count=int(entries + exits),
    )
