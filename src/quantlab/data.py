"""Market-data loading, normalization, and deterministic demo data."""

from __future__ import annotations

from typing import Final

import numpy as np
import pandas as pd

OHLCV_COLUMNS: Final[tuple[str, ...]] = ("open", "high", "low", "close", "volume")


def normalize_ohlcv(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a validated OHLCV frame with a sorted DatetimeIndex.

    A CSV must contain a close column. Open/high/low are filled from close when
    absent, and volume defaults to zero. Duplicate timestamps keep the last row.
    """
    if frame is None or frame.empty:
        raise ValueError("行情数据为空。")

    data = frame.copy()
    if isinstance(data.columns, pd.MultiIndex):
        known = set(OHLCV_COLUMNS) | {"adj close"}
        chosen_level = None
        for level in range(data.columns.nlevels):
            values = {str(value).strip().lower() for value in data.columns.get_level_values(level)}
            if values.intersection(known):
                chosen_level = level
                break
        if chosen_level is None:
            raise ValueError("无法识别行情数据列，请提供 Open/High/Low/Close/Volume。")
        data.columns = data.columns.get_level_values(chosen_level)

    data.columns = [str(column).strip().lower().replace(" ", "_") for column in data.columns]
    data = data.rename(columns={"adj_close": "close", "datetime": "date", "timestamp": "date"})

    if "date" in data.columns:
        data["date"] = pd.to_datetime(data["date"], errors="coerce")
        data = data.dropna(subset=["date"]).set_index("date")
    else:
        data.index = pd.to_datetime(data.index, errors="coerce")

    data.index = pd.DatetimeIndex(data.index)
    if data.index.tz is not None:
        data.index = data.index.tz_convert(None)
    data.index.name = "date"
    data = data[~data.index.isna()].sort_index()
    data = data[~data.index.duplicated(keep="last")]

    if "close" not in data.columns:
        raise ValueError("数据至少需要包含 Close 列。")

    for column in OHLCV_COLUMNS:
        if column not in data.columns:
            data[column] = data["close"] if column != "volume" else 0.0
        data[column] = pd.to_numeric(data[column], errors="coerce")

    data = data.loc[:, list(OHLCV_COLUMNS)].dropna(subset=["close"])
    data = data[data["close"] > 0]
    if data.empty:
        raise ValueError("清洗后没有有效的收盘价数据。")

    for column in ("open", "high", "low"):
        data[column] = data[column].fillna(data["close"])
    data["volume"] = data["volume"].fillna(0).clip(lower=0)
    if (data[["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError("OHLC 价格必须全部大于 0。")
    if (data["high"] < data[["open", "close"]].max(axis=1)).any():
        raise ValueError("OHLC 数据异常：High 不能低于 Open 或 Close。")
    if (data["low"] > data[["open", "close"]].min(axis=1)).any():
        raise ValueError("OHLC 数据异常：Low 不能高于 Open 或 Close。")
    if (data["high"] < data["low"]).any():
        raise ValueError("OHLC 数据异常：High 不能低于 Low。")
    return data.astype(float)


def load_yahoo_data(symbol: str, start: str, end: str) -> pd.DataFrame:
    """Download adjusted daily bars from Yahoo Finance via yfinance."""
    ticker = symbol.strip().upper()
    if not ticker:
        raise ValueError("请输入有效的证券代码。")
    try:
        import yfinance as yf
    except ImportError as exc:  # pragma: no cover - dependency is declared
        raise RuntimeError("缺少 yfinance，请运行 pip install -e . 安装依赖。") from exc

    frame = yf.download(
        ticker,
        start=start,
        end=end,
        auto_adjust=True,
        progress=False,
        threads=False,
    )
    if frame is None or frame.empty:
        raise ValueError(f"没有获取到 {ticker} 的行情数据，请检查代码或日期范围。")
    return normalize_ohlcv(frame)


def make_demo_data(
    symbol: str = "DEMO",
    periods: int = 900,
    seed: int = 7,
    start: str = "2020-01-01",
) -> pd.DataFrame:
    """Generate reproducible synthetic OHLCV data for demos and tests.

    This data is simulated and must never be mistaken for tradable market quotes.
    """
    if periods < 2:
        raise ValueError("periods 必须至少为 2。")
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=start, periods=periods)
    innovations = rng.normal(loc=0.00025, scale=0.014, size=periods)
    close = 100.0 * np.exp(np.cumsum(innovations))
    overnight = rng.normal(0, 0.003, size=periods)
    open_price = close * (1 + overnight)
    spread = np.abs(rng.normal(0.004, 0.002, size=periods))
    high = np.maximum(open_price, close) * (1 + spread)
    low = np.minimum(open_price, close) * (1 - spread)
    volume = rng.integers(500_000, 4_000_000, size=periods)
    frame = pd.DataFrame(
        {"open": open_price, "high": high, "low": low, "close": close, "volume": volume},
        index=dates,
    )
    frame.index.name = "date"
    frame.attrs["symbol"] = symbol
    frame.attrs["synthetic"] = True
    return normalize_ohlcv(frame)
