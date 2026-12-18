"""Tail-risk and rolling risk diagnostics."""

from __future__ import annotations

import numpy as np
import pandas as pd


def risk_summary(returns: pd.Series, confidence: float = 0.95) -> dict[str, float]:
    """Historical one-day VaR/CVaR, expressed as positive loss fractions."""
    values = returns.dropna().astype(float)
    if values.empty:
        raise ValueError("收益序列为空，无法计算风险指标。")
    if not 0.5 < confidence < 1:
        raise ValueError("confidence 必须介于 0.5 和 1 之间。")
    cutoff = float(values.quantile(1 - confidence))
    tail = values[values <= cutoff]
    return {
        "var": max(0.0, -cutoff),
        "cvar": max(0.0, -float(tail.mean())) if not tail.empty else 0.0,
        "worst_day": float(values.min()),
        "best_day": float(values.max()),
    }


def rolling_risk_frame(
    returns: pd.Series,
    equity: pd.Series,
    window: int = 60,
) -> pd.DataFrame:
    if window < 2:
        raise ValueError("滚动窗口必须大于等于 2。")
    volatility = returns.rolling(window).std() * np.sqrt(252)
    rolling_sharpe = (
        returns.rolling(window).mean()
        / returns.rolling(window).std().replace(0, np.nan)
        * np.sqrt(252)
    )
    drawdown = equity / equity.cummax() - 1
    return pd.DataFrame(
        {
            "rolling_volatility": volatility,
            "rolling_sharpe": rolling_sharpe,
            "drawdown": drawdown,
        }
    )
