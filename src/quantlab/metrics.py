"""Performance statistics with explicit annualization conventions."""

from __future__ import annotations

import numpy as np
import pandas as pd


def performance_metrics(equity: pd.Series, returns: pd.Series) -> dict[str, float]:
    """Compute daily-bar performance statistics using 252 trading days/year."""
    equity = equity.dropna().astype(float)
    returns = returns.dropna().astype(float)
    if equity.empty or returns.empty:
        raise ValueError("无法对空的净值或收益序列计算指标。")

    total_return = float(equity.iloc[-1] / equity.iloc[0] - 1)
    elapsed_days = max((equity.index[-1] - equity.index[0]).days, 1)
    years = elapsed_days / 365.25
    cagr = float((equity.iloc[-1] / equity.iloc[0]) ** (1 / years) - 1) if equity.iloc[-1] > 0 else -1.0
    annual_volatility = float(returns.std(ddof=1) * np.sqrt(252)) if len(returns) > 1 else 0.0
    daily_mean = float(returns.mean())
    sharpe = float(daily_mean / returns.std(ddof=1) * np.sqrt(252)) if len(returns) > 1 and returns.std(ddof=1) > 0 else 0.0

    downside = np.minimum(returns.to_numpy(), 0.0)
    downside_deviation = float(np.sqrt(np.mean(np.square(downside))))
    sortino = float(daily_mean / downside_deviation * np.sqrt(252)) if downside_deviation > 0 else 0.0

    drawdown = equity / equity.cummax() - 1
    max_drawdown = float(drawdown.min())
    calmar = float(cagr / abs(max_drawdown)) if max_drawdown < 0 else 0.0
    positive_sum = float(returns[returns > 0].sum())
    negative_sum = float(abs(returns[returns < 0].sum()))
    profit_factor = positive_sum / negative_sum if negative_sum > 0 else float("inf") if positive_sum > 0 else 0.0

    return {
        "total_return": total_return,
        "cagr": cagr,
        "annual_volatility": annual_volatility,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown": max_drawdown,
        "calmar": calmar,
        "win_day_ratio": float((returns > 0).mean()),
        "profit_factor": float(profit_factor),
    }
