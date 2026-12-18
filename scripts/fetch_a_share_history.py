"""Download a reproducible 3+ year A-share daily dataset from BaoStock."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import baostock as bs
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_START = "2023-01-01"
STOCKS = {
    "sh.600519": "贵州茅台",
    "sz.000858": "五粮液",
    "sh.601318": "中国平安",
    "sh.600036": "招商银行",
    "sz.300750": "宁德时代",
}
BENCHMARK = {"sh.000300": "沪深300"}

STOCK_FIELDS = (
    "date,code,open,high,low,close,preclose,volume,amount,"
    "adjustflag,turn,tradestatus,pctChg,isST"
)
INDEX_FIELDS = "date,code,open,high,low,close,preclose,volume,amount,pctChg"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_frame(
    code: str,
    fields: str,
    start_date: str,
    end_date: str,
    adjustflag: str,
) -> pd.DataFrame:
    response = bs.query_history_k_data_plus(
        code,
        fields,
        start_date=start_date,
        end_date=end_date,
        frequency="d",
        adjustflag=adjustflag,
    )
    if response.error_code != "0":
        raise RuntimeError(
            f"{code} 请求失败：{response.error_code} {response.error_msg}"
        )

    records: list[list[str]] = []
    while response.next():
        records.append(response.get_row_data())
    frame = pd.DataFrame(records, columns=response.fields)
    if frame.empty:
        raise RuntimeError(f"{code} 在 {start_date} 至 {end_date} 没有返回数据。")

    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    numeric_columns = [
        column
        for column in (
            "open", "high", "low", "close", "preclose",
            "volume", "amount", "turn", "pctChg"
        )
        if column in frame.columns
    ]
    for column in numeric_columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=["date", "open", "high", "low", "close"])
    frame = frame.sort_values("date").drop_duplicates("date", keep="last")
    if frame.empty:
        raise RuntimeError(f"{code} 清洗后没有有效 OHLC 数据。")
    if (frame[["open", "high", "low", "close"]] <= 0).any().any():
        raise RuntimeError(f"{code} 存在非正 OHLC 价格。")
    if (frame["high"] < frame[["open", "close"]].max(axis=1)).any():
        raise RuntimeError(f"{code} High 低于 Open 或 Close。")
    if (frame["low"] > frame[["open", "close"]].min(axis=1)).any():
        raise RuntimeError(f"{code} Low 高于 Open 或 Close。")
    if (frame["volume"] < 0).any() or (frame["amount"] < 0).any():
        raise RuntimeError(f"{code} 存在负成交量或负成交额。")
    return frame


def write_dataset(
    frame: pd.DataFrame,
    path: Path,
    code: str,
    name: str,
    adjustment: str,
    provider_adjustflag: str,
) -> dict[str, Any]:
    frame.to_csv(path, index=False, float_format="%.8f")
    try:
        relative_path = str(path.relative_to(ROOT))
    except ValueError:
        relative_path = str(path)
    return {
        "code": code,
        "name": name,
        "adjustment": adjustment,
        "adjustflag": provider_adjustflag,
        "rows": int(len(frame)),
        "first_date": frame["date"].min().date().isoformat(),
        "last_date": frame["date"].max().date().isoformat(),
        "sha256": sha256_file(path),
        "file": relative_path,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-date", default=DEFAULT_START)
    parser.add_argument("--end-date", default=date.today().isoformat())
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / "real_a_share")
    parser.add_argument("--minimum-years", type=int, default=3)
    args = parser.parse_args()

    start = pd.Timestamp(args.start_date)
    end = pd.Timestamp(args.end_date)
    if start >= end:
        parser.error("--start-date must be earlier than --end-date")
    if args.minimum_years < 3:
        parser.error("--minimum-years must be at least 3")

    output_dir = args.output_dir
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    output_dir = output_dir.resolve()
    stocks_dir = output_dir / "stocks"
    index_dir = output_dir / "indices"
    stocks_dir.mkdir(parents=True, exist_ok=True)
    index_dir.mkdir(parents=True, exist_ok=True)

    login = bs.login()
    if login.error_code != "0":
        raise RuntimeError(f"BaoStock login failed: {login.error_code} {login.error_msg}")

    datasets: dict[str, dict[str, Any]] = {}
    try:
        for code, name in STOCKS.items():
            short_code = code.split(".")[1]
            for adjustflag, suffix, adjustment in (
                ("2", "qfq", "前复权"),
                ("3", "raw", "不复权"),
            ):
                frame = fetch_frame(
                    code, STOCK_FIELDS, args.start_date, args.end_date, adjustflag
                )
                minimum_first_date = end - pd.DateOffset(years=args.minimum_years)
                if pd.Timestamp(frame["date"].min()) > minimum_first_date:
                    raise RuntimeError(
                        f"{code} 实际历史不足 {args.minimum_years} 年："
                        f"{frame['date'].min().date()} 至 {frame['date'].max().date()}"
                    )
                if len(frame) < 700:
                    raise RuntimeError(f"{code} 只有 {len(frame)} 根日线，少于 700 根。")
                path = stocks_dir / f"{short_code}_{suffix}.csv"
                key = f"{code}_{suffix}"
                datasets[key] = write_dataset(
                    frame, path, code, name, adjustment, adjustflag
                )
                print(
                    f"[OK] {code} {adjustment}: {len(frame)} rows "
                    f"{datasets[key]['first_date']} -> {datasets[key]['last_date']}"
                )
                time.sleep(0.3)

        for code, name in BENCHMARK.items():
            frame = fetch_frame(
                code, INDEX_FIELDS, args.start_date, args.end_date, "3"
            )
            if len(frame) < 700:
                raise RuntimeError(f"{code} 只有 {len(frame)} 根指数日线，少于 700 根。")
            path = index_dir / "000300_csi300.csv"
            datasets[f"{code}_raw"] = write_dataset(
                frame, path, code, name, "指数原始行情", "3"
            )
            print(
                f"[OK] {code} {name}: {len(frame)} rows "
                f"{datasets[f'{code}_raw']['first_date']} -> {datasets[f'{code}_raw']['last_date']}"
            )
    finally:
        bs.logout()

    manifest = {
        "provider": "BaoStock",
        "provider_package": "baostock>=0.9.4",
        "provider_docs": "https://github.com/baostock/baostock/blob/master/docs/pythonAPI.md",
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "requested_start_date": args.start_date,
        "requested_end_date": args.end_date,
        "minimum_calendar_years": args.minimum_years,
        "price_convention": {
            "qfq": "BaoStock forward-adjusted (adjustflag=2); use for price-return research",
            "raw": "Unadjusted OHLC (adjustflag=3); retain for audit and execution-price context",
            "volume": "Shares as supplied by BaoStock",
            "amount": "CNY as supplied by BaoStock",
        },
        "symbols": datasets,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"[DONE] Saved real A-share dataset manifest: {manifest_path}")
    print(f"[DONE] Dataset files: {len(datasets)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
