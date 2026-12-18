"""Unit tests for the local snapshot store maintained by the 通达信 connector."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from quantlab.tdx_store import (
    apply_tdx_payload,
    get_tdx_manifest,
    list_tdx_instruments,
    load_tdx_data,
    normalize_tdx_code,
    parse_kline_payload,
    upsert_tdx_bars,
)

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT_DIR = ROOT / "data" / "tdx"


def _row(day: str, close: float, *, volume: int = 1000, amount: float = 1_000_000.0) -> dict:
    return {
        "Data": day,
        "Open": close - 1,
        "High": close + 1,
        "Low": close - 2,
        "Close": close,
        "Volume": volume,
        "Amount": amount,
    }


def _payload(rows: list[dict], *, code: str = "600519", name: str = "贵州茅台") -> str:
    return json.dumps(
        {
            "Code": code,
            "AttachInfo": {"Name": name, "HqDate": "20260105"},
            "Rows": rows,
        },
        ensure_ascii=False,
    )


def test_parse_kline_payload_handles_prose_prefix_and_trailer():
    raw = (
        "【贵州茅台】600519 | 现价: 1500.00 (+1.00%)\n\n详细K线数据:\n"
        + _payload([_row("20260105", 1500.0), _row("20260106", 1510.0)])
        + "\n[MCP App候选元数据] trailing instructions"
    )
    bars, meta = parse_kline_payload(raw)
    assert list(bars.columns) == ["open", "high", "low", "close", "volume", "amount"]
    assert list(bars.index.strftime("%Y-%m-%d")) == ["2026-01-05", "2026-01-06"]
    assert bars.loc["2026-01-06", "close"] == pytest.approx(1510.0)
    assert bars.loc["2026-01-06", "amount"] == pytest.approx(1_000_000.0)
    assert meta == {
        "code": "600519",
        "name": "贵州茅台",
        "hq_date": "20260105",
        "row_count": 2,
    }


def test_parse_kline_payload_rejects_empty_or_invalid_content():
    with pytest.raises(ValueError, match="空数据"):
        parse_kline_payload({"Code": "600519", "Rows": []})
    with pytest.raises(ValueError, match="没有 JSON"):
        parse_kline_payload("该条件下无K线数据")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("600519", "600519"),
        ("sh.600519", "600519"),
        ("300750.SZ", "300750"),
        (858, "000858"),
    ],
)
def test_normalize_tdx_code(raw, expected):
    assert normalize_tdx_code(raw) == expected


def test_normalize_tdx_code_rejects_non_six_digit_codes():
    with pytest.raises(ValueError, match="6 位数字"):
        normalize_tdx_code("60051")
    with pytest.raises(ValueError, match="6 位数字"):
        normalize_tdx_code("AAPL")


def test_upsert_initializes_then_merges_incremental_updates(tmp_path):
    first = parse_kline_payload(
        _payload([_row("20260105", 1500.0), _row("20260106", 1510.0)])
    )[0]
    initial = upsert_tdx_bars(
        "600519",
        first,
        name="贵州茅台",
        setcode="1",
        data_dir=tmp_path,
        timestamp="2026-01-06T16:00:00+08:00",
    )
    assert initial["mode"] == "initialized"
    assert initial["rows"] == 2
    assert initial["rows_added"] == 2
    assert initial["rows_updated"] == 0
    assert (tmp_path / "600519.csv").exists()
    manifest = get_tdx_manifest(tmp_path)
    assert manifest["provider"] == "通达信连接器"
    assert manifest["symbols"]["600519"]["first_date"] == "2026-01-05"
    assert manifest["symbols"]["600519"]["update_count"] == 1

    update_payload = _payload(
        [_row("20260106", 1520.0), _row("20260107", 1530.0)]
    )
    summary = apply_tdx_payload(
        update_payload,
        name="贵州茅台",
        setcode="1",
        data_dir=tmp_path,
        timestamp="2026-01-07T16:00:00+08:00",
    )
    assert summary["mode"] == "incremental"
    assert summary["rows"] == 3
    assert summary["rows_added"] == 1
    assert summary["rows_updated"] == 1
    assert summary["initialized_at"] == "2026-01-06T16:00:00+08:00"
    assert summary["updated_at"] == "2026-01-07T16:00:00+08:00"
    assert summary["update_count"] == 2

    stored = load_tdx_data("600519", data_dir=tmp_path)
    assert len(stored) == 3
    assert stored.loc[pd.Timestamp("2026-01-06"), "close"] == pytest.approx(1520.0)
    assert stored.attrs["provider"] == "通达信连接器"
    assert stored.attrs["name"] == "贵州茅台"
    assert stored.attrs["adjustment"] == "前复权"

    replay = apply_tdx_payload(
        update_payload,
        data_dir=tmp_path,
        timestamp="2026-01-07T17:00:00+08:00",
    )
    assert replay["mode"] == "incremental"
    assert replay["rows_added"] == 0
    assert replay["rows_updated"] == 0
    assert replay["rows"] == 3


def test_load_tdx_data_filters_inclusive_dates_and_reports_missing(tmp_path):
    bars = parse_kline_payload(
        _payload(
            [
                _row("20260105", 1500.0),
                _row("20260106", 1510.0),
                _row("20260107", 1520.0),
            ]
        )
    )[0]
    upsert_tdx_bars("600519", bars, name="贵州茅台", data_dir=tmp_path)

    window = load_tdx_data("600519", start="2026-01-06", end="2026-01-07", data_dir=tmp_path)
    assert list(window.index.strftime("%Y-%m-%d")) == ["2026-01-06", "2026-01-07"]
    assert list(window.columns) == ["open", "high", "low", "close", "volume"]

    with pytest.raises(ValueError, match="未找到 000858"):
        load_tdx_data("000858", data_dir=tmp_path)
    with pytest.raises(ValueError, match="没有行情数据"):
        load_tdx_data("600519", start="2027-01-01", data_dir=tmp_path)

    instruments = list_tdx_instruments(tmp_path)
    assert [item["code"] for item in instruments] == ["600519"]
    assert instruments[0]["rows"] == 3


@pytest.mark.skipif(not (SNAPSHOT_DIR / "manifest.json").exists(), reason="bundled TDX sample snapshot is optional")
def test_bundled_tdx_snapshot_is_ready_for_the_workbench():
    instruments = list_tdx_instruments(SNAPSHOT_DIR)
    assert {item["code"] for item in instruments} == {
        "600519",
        "000858",
        "601318",
        "600036",
        "300750",
    }
    manifest = get_tdx_manifest(SNAPSHOT_DIR)
    assert manifest["provider"] == "通达信连接器"
    for item in instruments:
        assert item["adjustment"] == "前复权"
        assert item["rows"] >= 1300
        assert item["update_count"] >= 1

    bars = load_tdx_data("600519", data_dir=SNAPSHOT_DIR)
    assert bars.index.is_unique and bars.index.is_monotonic_increasing
    assert len(bars) >= 1300
    assert not bars.isna().any().any()
    assert (bars[["open", "high", "low", "close"]] > 0).all().all()
    assert (bars["high"] >= bars[["open", "close"]].max(axis=1)).all()
    assert (bars["low"] <= bars[["open", "close"]].min(axis=1)).all()
    assert bars.attrs["provider"] == "通达信连接器"



def test_compound_instrument_identity_and_immutable_versions(tmp_path):
    bars = parse_kline_payload(
        _payload([_row("20260105", 1500.0)])
    )[0]
    first = upsert_tdx_bars(
        "600519", bars, name="贵州茅台", exchange="SH", asset_type="stock",
        data_dir=tmp_path, timestamp="2026-01-05T16:00:00+08:00",
    )
    second_bars = parse_kline_payload(
        _payload([_row("20260105", 1510.0)])
    )[0]
    second = upsert_tdx_bars(
        "600519", second_bars, name="贵州茅台", exchange="SH", asset_type="stock",
        data_dir=tmp_path, timestamp="2026-01-06T16:00:00+08:00",
    )
    assert first["instrument_id"] == "SH.600519.stock"
    assert second["rows_updated"] == 1
    assert len(second["versions"]) == 2
    assert (tmp_path / second["versions"][0]).exists()
    assert (tmp_path / second["versions"][1]).exists()

    latest = load_tdx_data("600519", exchange="SH", asset_type="stock", data_dir=tmp_path)
    historical = load_tdx_data(
        "600519", exchange="SH", asset_type="stock", data_dir=tmp_path,
        version=Path(first["versions"][0]).name,
    )
    assert latest.iloc[-1]["close"] == pytest.approx(1510.0)
    assert historical.iloc[-1]["close"] == pytest.approx(1500.0)

    with pytest.raises(ValueError, match="多个证券"):
        load_tdx_data("600519", data_dir=tmp_path)



def test_same_six_digit_code_can_be_stored_for_multiple_markets(tmp_path):
    sh_bars = parse_kline_payload(
        _payload([_row("20260105", 1500.0)])
    )[0]
    sz_bars = parse_kline_payload(
        _payload([_row("20260105", 25.0)])
    )[0]
    upsert_tdx_bars(
        "600519", sh_bars, exchange="SH", asset_type="stock", data_dir=tmp_path
    )
    upsert_tdx_bars(
        "600519", sz_bars, exchange="SZ", asset_type="bond", data_dir=tmp_path
    )

    assert (tmp_path / "SH.600519.stock.csv").exists()
    assert (tmp_path / "SZ.600519.bond.csv").exists()
    assert load_tdx_data(
        "600519", exchange="SH", asset_type="stock", data_dir=tmp_path
    ).iloc[-1]["close"] == pytest.approx(1500.0)
    assert load_tdx_data(
        "600519", exchange="SZ", asset_type="bond", data_dir=tmp_path
    ).iloc[-1]["close"] == pytest.approx(25.0)
    with pytest.raises(ValueError, match="多个证券"):
        load_tdx_data("600519", data_dir=tmp_path)
    with pytest.raises(ValueError, match="必须同时指定"):
        upsert_tdx_bars("600519", sh_bars, data_dir=tmp_path)


def test_compound_key_update_migrates_legacy_code_only_snapshot(tmp_path):
    bars = parse_kline_payload(
        _payload([_row("20260105", 1500.0), _row("20260106", 1510.0)])
    )[0]
    upsert_tdx_bars("600519", bars, name="贵州茅台", data_dir=tmp_path)
    update = parse_kline_payload(
        _payload([_row("20260107", 1520.0)])
    )[0]
    result = upsert_tdx_bars(
        "600519", update, name="贵州茅台", exchange="SH", asset_type="stock",
        data_dir=tmp_path,
    )
    assert result["mode"] == "incremental"
    assert result["rows"] == 3
    assert load_tdx_data(
        "600519", exchange="SH", asset_type="stock", data_dir=tmp_path
    ).shape[0] == 3
    assert load_tdx_data("600519", data_dir=tmp_path).shape[0] == 3
    assert list(get_tdx_manifest(tmp_path)["symbols"]) == ["SH.600519.stock"]



def test_store_rejects_mixed_adjustment_modes_for_one_instrument(tmp_path):
    bars = parse_kline_payload(_payload([_row("20260105", 1500.0)]))[0]
    upsert_tdx_bars(
        "600519", bars, exchange="SH", asset_type="stock",
        adjustment="前复权", data_dir=tmp_path,
    )
    with pytest.raises(ValueError, match="不能混合不同复权口径"):
        upsert_tdx_bars(
            "600519", bars, exchange="SH", asset_type="stock",
            adjustment="不复权", data_dir=tmp_path,
        )



def test_historical_snapshot_hash_is_verified_before_reading(tmp_path):
    bars = parse_kline_payload(_payload([_row("20260105", 1500.0)]))[0]
    result = upsert_tdx_bars(
        "600519", bars, exchange="SH", asset_type="stock", data_dir=tmp_path,
        timestamp="2026-01-05T16:00:00+08:00",
    )
    relative = result["versions"][0]
    version_path = tmp_path / relative
    version_path.write_text("tampered", encoding="utf-8")
    with pytest.raises(ValueError, match="版本校验失败"):
        load_tdx_data(
            "600519", exchange="SH", asset_type="stock", data_dir=tmp_path,
            version=version_path.name,
        )
