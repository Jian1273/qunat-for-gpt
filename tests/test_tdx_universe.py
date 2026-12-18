"""Tests for full-market TDX universe validation and batch ingestion."""
import json

import pandas as pd
import pytest

from quantlab.tdx_universe import (
    build_tdx_coverage_report,
    ingest_tdx_payload_batch,
    list_tdx_jobs,
    load_tdx_universe,
    retry_failed_tdx_job,
    save_tdx_universe,
)


def _payload(code: str, name: str) -> str:
    return json.dumps({
        "Code": code,
        "AttachInfo": {"Name": name},
        "Rows": [{
            "Data": "20261217",
            "Open": 10,
            "High": 11,
            "Low": 9,
            "Close": 10.5,
            "Volume": 1000,
            "Amount": 10000,
        }],
    }, ensure_ascii=False)


def test_universe_requires_exchange_asset_type_and_unique_codes():
    valid = pd.DataFrame([
        {"code": "600519", "name": "贵州茅台", "exchange": "SH", "asset_type": "stock"},
        {"code": "000858", "name": "五粮液", "exchange": "SZ", "asset_type": "stock"},
    ])
    result = load_tdx_universe(valid)
    assert result["instrument_id"].tolist() == [
        "SH.600519.stock",
        "SZ.000858.stock",
    ]

    duplicate_code = pd.concat([
        valid,
        pd.DataFrame([{
            "code": "600519", "name": "重复代码", "exchange": "SZ", "asset_type": "bond"
        }]),
    ], ignore_index=True)
    cross_market = load_tdx_universe(duplicate_code)
    assert len(cross_market) == 3
    assert cross_market["instrument_id"].nunique() == 3


def test_universe_rejects_missing_fields_and_duplicate_instrument():
    with pytest.raises(ValueError, match="缺少必要字段"):
        load_tdx_universe(pd.DataFrame([{"code": "600519"}]))

    duplicated = pd.DataFrame([
        {"code": "600519", "name": "贵州茅台", "exchange": "SH", "asset_type": "stock"},
        {"code": "600519", "name": "贵州茅台", "exchange": "SH", "asset_type": "stock"},
    ])
    with pytest.raises(ValueError, match="重复"):
        load_tdx_universe(duplicated)


def test_batch_ingest_isolates_failures_and_persists_job(tmp_path):
    payload_dir = tmp_path / "payloads"
    payload_dir.mkdir()
    (payload_dir / "600519.json").write_text(_payload("600519", "贵州茅台"), encoding="utf-8")
    (payload_dir / "bad.txt").write_text("not a connector payload", encoding="utf-8")
    universe = pd.DataFrame([{
        "code": "600519", "name": "贵州茅台", "exchange": "SH", "asset_type": "stock"
    }])

    report = ingest_tdx_payload_batch(
        payload_dir, tmp_path / "store", universe=universe
    )
    assert report["status"] == "partial"
    assert report["total"] == 2
    assert report["succeeded"] == 1
    assert report["failed"] == 1
    assert len(list_tdx_jobs(tmp_path / "store")) == 1
    assert (tmp_path / "store" / "SH.600519.stock.csv").exists()


def test_coverage_report_compares_universe_with_local_snapshots(tmp_path):
    payload_dir = tmp_path / "payloads"
    payload_dir.mkdir()
    (payload_dir / "600519.json").write_text(_payload("600519", "贵州茅台"), encoding="utf-8")
    universe = pd.DataFrame([
        {"code": "600519", "name": "贵州茅台", "exchange": "SH", "asset_type": "stock"},
        {"code": "000858", "name": "五粮液", "exchange": "SZ", "asset_type": "stock"},
    ])
    store_dir = tmp_path / "store"
    save_tdx_universe(universe, store_dir)
    ingest_tdx_payload_batch(payload_dir, store_dir, universe=universe)

    report = build_tdx_coverage_report(store_dir)
    assert report["universe_count"] == 2
    assert report["available_count"] == 1
    assert report["missing_count"] == 1
    assert report["coverage_ratio"] == pytest.approx(0.5)
    assert (store_dir / "SH.600519.stock.csv").exists()



def test_batch_requires_market_hint_when_same_code_exists_in_multiple_markets(tmp_path):
    payload_dir = tmp_path / "payloads"
    payload_dir.mkdir()
    (payload_dir / "ambiguous.json").write_text(
        _payload("600519", "测试证券"), encoding="utf-8"
    )
    universe = pd.DataFrame([
        {"code": "600519", "name": "沪市证券", "exchange": "SH", "asset_type": "stock"},
        {"code": "600519", "name": "深市证券", "exchange": "SZ", "asset_type": "stock"},
    ])
    report = ingest_tdx_payload_batch(payload_dir, tmp_path / "store", universe=universe)
    assert report["failed"] == 1
    assert "多个市场" in report["items"][0]["error"]
    assert not (tmp_path / "store" / "SH.600519.stock.csv").exists()
    assert not (tmp_path / "store" / "SZ.600519.stock.csv").exists()


def test_batch_uses_exchange_prefix_for_compound_instrument_identity(tmp_path):
    payload_dir = tmp_path / "payloads"
    payload_dir.mkdir()
    (payload_dir / "sh.json").write_text(
        _payload("SH.600519", "沪市证券"), encoding="utf-8"
    )
    universe = pd.DataFrame([
        {"code": "600519", "name": "沪市证券", "exchange": "SH", "asset_type": "stock"},
        {"code": "600519", "name": "深市证券", "exchange": "SZ", "asset_type": "stock"},
    ])
    report = ingest_tdx_payload_batch(payload_dir, tmp_path / "store", universe=universe)
    assert report["succeeded"] == 1
    assert (tmp_path / "store" / "SH.600519.stock.csv").exists()
    assert not (tmp_path / "store" / "SZ.600519.stock.csv").exists()



def test_coverage_does_not_double_count_ambiguous_legacy_code_only_snapshot(tmp_path):
    from quantlab.tdx_store import parse_kline_payload, upsert_tdx_bars

    bars = parse_kline_payload(_payload("600519", "旧版快照"))[0]
    upsert_tdx_bars("600519", bars, data_dir=tmp_path)
    universe = pd.DataFrame([
        {"code": "600519", "name": "沪市证券", "exchange": "SH", "asset_type": "stock"},
        {"code": "600519", "name": "深市证券", "exchange": "SZ", "asset_type": "stock"},
    ])
    report = build_tdx_coverage_report(tmp_path, universe=universe)
    assert report["available_count"] == 0
    assert report["missing_count"] == 2



def test_retry_failed_job_processes_only_failed_payload_files(tmp_path):
    payload_dir = tmp_path / "payloads"
    payload_dir.mkdir()
    (payload_dir / "600519.json").write_text(
        _payload("600519", "贵州茅台"), encoding="utf-8"
    )
    failed_path = payload_dir / "000858.json"
    failed_path.write_text("invalid payload", encoding="utf-8")
    universe = pd.DataFrame([
        {"code": "600519", "name": "贵州茅台", "exchange": "SH", "asset_type": "stock"},
        {"code": "000858", "name": "五粮液", "exchange": "SZ", "asset_type": "stock"},
    ])
    store_dir = tmp_path / "store"
    first = ingest_tdx_payload_batch(
        payload_dir, store_dir, universe=universe, adjustment="不复权"
    )
    assert first["succeeded"] == 1
    assert first["failed"] == 1

    failed_path.write_text(_payload("000858", "五粮液"), encoding="utf-8")
    retried = retry_failed_tdx_job(store_dir, first["job_id"], universe=universe)
    assert retried["parent_job_id"] == first["job_id"]
    assert retried["total"] == 1
    assert retried["succeeded"] == 1
    assert retried["items"][0]["file"] == "000858.json"
    assert (store_dir / "SZ.000858.stock.csv").exists()
    from quantlab.tdx_store import get_tdx_manifest
    assert get_tdx_manifest(store_dir)["symbols"]["SZ.000858.stock"]["adjustment"] == "不复权"
