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


def _build_rebalance_schedule(
    target_weights: pd.DataFrame,
    price_index: pd.DatetimeIndex,
    assets: pd.Index,
) -> tuple[pd.DataFrame, pd.Series]:
    """Map each supplied weight row to the next available market date."""
    desired = target_weights.copy()
    desired.columns = [str(column).strip() for column in desired.columns]
    if desired.columns.has_duplicates:
        raise ValueError("目标权重矩阵不能包含重复的资产列。")
    unknown_assets = set(desired.columns) - set(assets)
    if unknown_assets:
        raise ValueError(f"权重中包含价格矩阵没有的资产: {sorted(unknown_assets)}")

    desired.index = pd.to_datetime(desired.index, errors="coerce")
    desired = desired.loc[~desired.index.isna()].sort_index()
    desired = desired[~desired.index.duplicated(keep="last")]
    if desired.index.tz is not None:
        desired.index = desired.index.tz_convert(None)
    desired = desired.apply(pd.to_numeric, errors="raise")
    desired = desired.reindex(columns=assets).fillna(0.0)

    values = desired.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("目标权重包含非有限数值。")
    if (desired < -1e-10).any().any():
        raise ValueError("当前组合引擎只支持非负权重，不支持做空。")
    if (desired.sum(axis=1) > 1.0 + 1e-8).any():
        raise ValueError("组合总权重不能超过 100%，当前版本不支持杠杆。")

    schedule = pd.DataFrame(np.nan, index=price_index, columns=assets, dtype=float)
    for rebalance_date, row in desired.iterrows():
        # Decisions are made at the signal date's close; execute at the next
        # available close, never at the same closing print.
        market_position = price_index.searchsorted(rebalance_date, side="right")
        if market_position < len(price_index):
            schedule.iloc[market_position] = row.to_numpy(dtype=float)

    rebalance_mask = schedule.notna().any(axis=1).rename("is_rebalance")
    if not rebalance_mask.any():
        raise ValueError("没有目标权重日期可以映射到价格日期。")
    return schedule.ffill().fillna(0.0), rebalance_mask


def run_portfolio_backtest(
    prices: pd.DataFrame,
    target_weights: pd.DataFrame,
    initial_capital: float = 100_000.0,
    commission_bps: float = 5.0,
    slippage_bps: float = 2.0,
) -> PortfolioResult:
    """Backtest a long-only portfolio with natural weight drift and rebalance costs.

    Each row in target_weights is a close-time rebalance decision. It is mapped
    to the next available price date strictly after that timestamp, where the
    rebalance is executed at the close. The new holdings earn the following
    close-to-close interval. Between decisions, holdings drift naturally.
    Weights are non-negative and sum to at most 100%; residual capital is
    zero-yield cash. Turnover cost is charged at execution.

    The benchmark is equal-weight buy-and-hold with equal initial dollar
    allocation and naturally drifting weights.
    """
    price_frame = _normalize_prices(prices)
    if not np.isfinite(initial_capital) or initial_capital <= 0:
        raise ValueError("初始资金必须是有限且大于 0 的数值。")
    if (
        not np.isfinite(commission_bps)
        or not np.isfinite(slippage_bps)
        or commission_bps < 0
        or slippage_bps < 0
    ):
        raise ValueError("手续费和滑点必须是有限且非负数值。")
    if target_weights is None or target_weights.empty:
        raise ValueError("目标权重矩阵为空。")

    desired, rebalance_mask = _build_rebalance_schedule(
        target_weights, price_frame.index, price_frame.columns
    )
    asset_returns = (
        price_frame.shift(-1).div(price_frame).sub(1.0).fillna(0.0)
    )
    cost_rate = (commission_bps + slippage_bps) / 10_000.0

    asset_count = price_frame.shape[1]
    current_weights = np.zeros(asset_count, dtype=float)
    held_weights = np.zeros((len(price_frame), asset_count), dtype=float)
    portfolio_returns = np.zeros(len(price_frame), dtype=float)
    turnovers = np.zeros(len(price_frame), dtype=float)

    for row_number, (_, daily_returns) in enumerate(asset_returns.iterrows()):
        daily_asset_returns = daily_returns.to_numpy(dtype=float)
        cost_fraction = 0.0

        # A close-time target is executed at this bar's close and is held
        # over the next close-to-close interval.
        if bool(rebalance_mask.iloc[row_number]):
            new_weights = desired.iloc[row_number].to_numpy(dtype=float)
            turnover = float(np.abs(new_weights - current_weights).sum())
            cost_fraction = turnover * cost_rate
            if cost_fraction >= 1.0:
                raise ValueError("当前手续费与滑点设置会消耗全部组合权益，请降低成本参数。")
            turnovers[row_number] = turnover
            current_weights = new_weights

        held_weights[row_number] = current_weights
        gross_return = float(np.dot(current_weights, daily_asset_returns))
        gross_growth = 1.0 + gross_return
        if gross_growth <= 0:
            raise ValueError("组合净值已归零或为负，无法继续计算权重漂移。")
        portfolio_returns[row_number] = gross_growth * (1.0 - cost_fraction) - 1.0
        current_weights = current_weights * (1.0 + daily_asset_returns) / gross_growth

    positions = pd.DataFrame(
        held_weights,
        index=price_frame.index,
        columns=price_frame.columns,
    )
    positions.columns.name = "asset"
    net_returns = pd.Series(
        portfolio_returns, index=price_frame.index, name="portfolio_return"
    )
    turnover = pd.Series(turnovers, index=price_frame.index, name="turnover")
    equity = ((1.0 + net_returns).cumprod() * float(initial_capital)).rename(
        "portfolio_equity"
    )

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
        target_weights=desired.rename_axis("date"),
        turnover=turnover,
        drawdown=drawdown,
        metrics=metrics,
        trade_count=int(entries + exits),
    )
