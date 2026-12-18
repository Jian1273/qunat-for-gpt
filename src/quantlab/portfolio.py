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
    """Map close-time weight decisions to the next available close."""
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
        # A decision made after a close cannot use that same closing price.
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
    """Backtest target weights with next-close execution and natural weight drift.

    Each row in target_weights is a close-time decision mapped to the next
    available close strictly after the signal timestamp. The instruction is
    executed at that close and held over the subsequent close-to-close interval.
    Holdings drift naturally between explicit rebalance dates. Weights are
    non-negative and sum to at most 100%; residual capital earns zero.

    The final close has no subsequent return interval in the sample, so an
    instruction scheduled only for that final close is not counted as a trade.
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
    market_returns = price_frame.pct_change(fill_method=None).iloc[1:]
    cost_rate = (commission_bps + slippage_bps) / 10_000.0

    asset_count = price_frame.shape[1]
    current_weights = np.zeros(asset_count, dtype=float)
    held_weights = np.zeros((len(price_frame) - 1, asset_count), dtype=float)
    portfolio_returns = np.zeros(len(price_frame) - 1, dtype=float)
    turnovers = np.zeros(len(price_frame) - 1, dtype=float)

    for period_number in range(len(price_frame) - 1):
        start_row = period_number
        daily_returns = market_returns.iloc[period_number].to_numpy(dtype=float)
        cost_fraction = 0.0

        # Execute close-time instructions at this interval's starting close.
        if bool(rebalance_mask.iloc[start_row]):
            new_weights = desired.iloc[start_row].to_numpy(dtype=float)
            turnover = float(np.abs(new_weights - current_weights).sum())
            cost_fraction = turnover * cost_rate
            if cost_fraction >= 1.0:
                raise ValueError("当前手续费与滑点设置会消耗全部组合权益，请降低成本参数。")
            turnovers[period_number] = turnover
            current_weights = new_weights

        held_weights[period_number] = current_weights
        gross_return = float(np.dot(current_weights, daily_returns))
        gross_growth = 1.0 + gross_return
        if gross_growth <= 0:
            raise ValueError("组合净值已归零或为负，无法继续计算权重漂移。")
        portfolio_returns[period_number] = gross_growth * (1.0 - cost_fraction) - 1.0
        current_weights = current_weights * (1.0 + daily_returns) / gross_growth

    start_dates = price_frame.index[:-1]
    end_dates = price_frame.index[1:]
    positions = pd.DataFrame(
        held_weights,
        index=start_dates,
        columns=price_frame.columns,
    )
    positions.columns.name = "asset"
    net_returns = pd.Series(
        portfolio_returns, index=end_dates, name="portfolio_return"
    )
    turnover = pd.Series(turnovers, index=start_dates, name="turnover")
    equity_values = np.concatenate(
        [[float(initial_capital)], float(initial_capital) * (1.0 + net_returns).cumprod().to_numpy()]
    )
    equity = pd.Series(equity_values, index=price_frame.index, name="portfolio_equity")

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
