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


def load_baostock_data(
    symbol: str,
    start: str,
    end: str,
    adjustflag: str = "2",
) -> pd.DataFrame:
    """Load real A-share daily bars from BaoStock.

    adjustflag='2' requests forward-adjusted prices; '3' requests raw prices.
    BaoStock volume is in shares and amount is in CNY. Install the optional
    connector using pip install -e ".[cn-data]".
    """
    code = symbol.strip().lower()
    if not code:
        raise ValueError("请输入 A 股代码，例如 600519、000858 或 sh.600519。")
    if "." not in code:
        if len(code) != 6 or not code.isdigit():
            raise ValueError("A 股代码必须是 6 位数字，也可使用 sh.600519 / sz.000858 格式。")
        code = ("sh." if code.startswith(("5", "6", "9")) else "sz.") + code
    if not code.startswith(("sh.", "sz.")):
        raise ValueError("当前 BaoStock 接入支持沪深 A 股代码。")
    if adjustflag not in {"2", "3"}:
        raise ValueError("复权口径仅支持前复权（2）或不复权（3）。")
    if pd.Timestamp(start) >= pd.Timestamp(end):
        raise ValueError("开始日期必须早于结束日期。")

    try:
        import baostock as bs
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError(
            '缺少 baostock，请运行 pip install -e ".[cn-data]" 安装 A 股数据依赖。'
        ) from exc

    fields = (
        "date,code,open,high,low,close,preclose,volume,amount,"
        "adjustflag,turn,tradestatus,pctChg,isST"
    )
    logged_in = False
    try:
        login = bs.login()
        if login.error_code != "0":
            raise RuntimeError(f"BaoStock 登录失败：{login.error_code} {login.error_msg}")
        logged_in = True
        response = bs.query_history_k_data_plus(
            code,
            fields,
            start_date=start,
            end_date=end,
            frequency="d",
            adjustflag=adjustflag,
        )
        if response.error_code != "0":
            raise RuntimeError(
                f"BaoStock 行情请求失败：{response.error_code} {response.error_msg}"
            )
        records = []
        while response.next():
            records.append(response.get_row_data())
        frame = pd.DataFrame(records, columns=response.fields)
        if frame.empty:
            raise ValueError(f"{code} 在 {start} 至 {end} 没有返回行情数据。")
        frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
        normalized = normalize_ohlcv(frame)
        normalized.attrs["provider"] = "BaoStock"
        normalized.attrs["symbol"] = code
        normalized.attrs["adjustment"] = "前复权" if adjustflag == "2" else "不复权"
        normalized.attrs["volume_unit"] = "shares"
        return normalized
    finally:
        if logged_in:
            bs.logout()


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
