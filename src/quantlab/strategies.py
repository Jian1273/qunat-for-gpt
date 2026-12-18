"""Transparent, long-only baseline strategies."""

from __future__ import annotations

import numpy as np
import pandas as pd


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Wilder-style RSI using exponentially weighted average gains and losses."""
    if period < 2:
        raise ValueError("RSI 周期必须大于等于 2。")
    delta = close.diff()
    gains = delta.clip(lower=0)
    losses = -delta.clip(upper=0)
    avg_gain = gains.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = losses.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    relative_strength = avg_gain / avg_loss.replace(0, np.nan)
    result = 100 - (100 / (1 + relative_strength))
    result = result.mask((avg_loss == 0) & (avg_gain > 0), 100)
    result = result.mask((avg_loss == 0) & (avg_gain == 0), 50)
    return result.fillna(50)


def generate_signal(
    data: pd.DataFrame,
    strategy: str,
    params: dict[str, float | int] | None = None,
) -> pd.Series:
    """Create a target exposure series in [0, 1], indexed by signal timestamp.

    Signals are calculated from the current bar's close. The backtest engine
    deliberately applies them on the next bar to prevent look-ahead bias.
    """
    params = params or {}
    close = data["close"].astype(float)

    if strategy == "buy_hold":
        signal = pd.Series(1.0, index=data.index)
    elif strategy == "ma_cross":
        fast = int(params.get("fast", 20))
        slow = int(params.get("slow", 60))
        if fast < 2 or slow <= fast:
            raise ValueError("均线参数必须满足 2 <= fast < slow。")
        fast_ma = close.rolling(fast, min_periods=fast).mean()
        slow_ma = close.rolling(slow, min_periods=slow).mean()
        signal = (fast_ma > slow_ma).astype(float)
        signal.loc[fast_ma.isna() | slow_ma.isna()] = 0.0
    elif strategy == "rsi_reversion":
        period = int(params.get("period", 14))
        entry = float(params.get("entry", 30))
        exit_level = float(params.get("exit", 55))
        if not 0 < entry < exit_level < 100:
            raise ValueError("RSI 参数必须满足 0 < 入场阈值 < 出场阈值 < 100。")
        strength = rsi(close, period)
        events = pd.Series(np.nan, index=data.index)
        events.loc[strength <= entry] = 1.0
        events.loc[strength >= exit_level] = 0.0
        signal = events.ffill().fillna(0.0)
    elif strategy == "momentum":
        lookback = int(params.get("lookback", 60))
        threshold = float(params.get("threshold", 0.0))
        if lookback < 2:
            raise ValueError("动量回看窗口必须大于等于 2。")
        momentum = close.pct_change(lookback)
        signal = (momentum > threshold).astype(float)
        signal.loc[momentum.isna()] = 0.0
    else:
        raise ValueError(f"不支持的策略: {strategy}")

    return signal.clip(0.0, 1.0).rename("target_exposure").astype(float)
