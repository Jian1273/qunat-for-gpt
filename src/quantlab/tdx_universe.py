"""Full-market universe validation and resumable TDX payload batch ingestion.

The upstream tdx-connector MCP performs network requests. This module handles
the local orchestration boundary: validate an imported security master, ingest
saved connector payloads independently, and persist an auditable job report.
"""
from __future__ import annotations

import json
import os
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from .tdx_store import apply_tdx_payload, get_tdx_manifest, parse_kline_payload

UNIVERSE_COLUMNS = ("code", "name", "exchange", "asset_type")


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def load_tdx_universe(source: str | Path | pd.DataFrame) -> pd.DataFrame:
    """Load a security master; reject ambiguous codes before they reach code-keyed storage."""
    if isinstance(source, pd.DataFrame):
        frame = source.copy()
    else:
        frame = pd.read_csv(source, dtype={"code": str, "setcode": str})

    missing = set(UNIVERSE_COLUMNS).difference(frame.columns)
    if missing:
        raise ValueError(f"证券清单缺少必要字段：{', '.join(sorted(missing))}")

    result = frame.copy()
    result["code"] = result["code"].map(_normalize_code)
    for column in ("name", "exchange", "asset_type"):
        result[column] = result[column].fillna("").astype(str).str.strip()
        if (result[column] == "").any():
            raise ValueError(f"证券清单字段 {column} 不允许为空。")

    result["exchange"] = result["exchange"].str.upper()
    invalid = sorted(set(result["exchange"]) - {"SH", "SZ", "BJ"})
    if invalid:
        raise ValueError(f"暂不支持的交易所标识：{', '.join(invalid)}")

    if "setcode" not in result:
        result["setcode"] = ""
    result["setcode"] = result["setcode"].fillna("").astype(str).str.strip()
    result["instrument_id"] = (
        result["exchange"] + "." + result["code"] + "." + result["asset_type"].str.lower()
    )
    if result["instrument_id"].duplicated().any():
        duplicates = result.loc[result["instrument_id"].duplicated(False), "instrument_id"]
        raise ValueError(f"证券清单存在重复 instrument_id：{', '.join(duplicates.tolist())}")

    return result.sort_values(["exchange", "code"]).reset_index(drop=True)


def _normalize_code(value: Any) -> str:
    """Normalize common TDX prefixes while preserving six-digit identifiers."""
    text = str(value).strip().upper()
    for prefix in ("SH.", "SZ.", "BJ."):
        text = text.removeprefix(prefix)
    for suffix in (".SH", ".SZ", ".BJ"):
        text = text.removesuffix(suffix)
    if len(text) != 6 or not text.isdigit():
        raise ValueError(f"证券代码必须为六位数字：{value}")
    return text


def save_tdx_universe(source: str | Path | pd.DataFrame, data_dir: str | Path) -> Path:
    """Validate and persist the imported security master."""
    universe = load_tdx_universe(source)
    root = Path(data_dir).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    target = root / "universe.csv"
    temporary = target.with_suffix(".csv.tmp")
    universe.drop(columns=["instrument_id"]).to_csv(temporary, index=False)
    os.replace(temporary, target)
    return target


def build_tdx_coverage_report(
    data_dir: str | Path,
    universe: str | Path | pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Compare the imported universe with local daily snapshots."""
    root = Path(data_dir).expanduser()
    manifest = get_tdx_manifest(root)
    if universe is None:
        universe_path = root / "universe.csv"
        if not universe_path.exists():
            raise ValueError("尚未导入全市场证券清单 universe.csv。")
        selected = load_tdx_universe(universe_path)
    else:
        selected = load_tdx_universe(universe)

    symbols = manifest.get("symbols", {})
    code_counts = selected["code"].value_counts().to_dict()
    records = []
    for item in selected.to_dict("records"):
        entry = symbols.get(item["instrument_id"], {})
        if not entry and code_counts.get(item["code"], 0) == 1:
            entry = symbols.get(item["code"], {})
        elif not entry:
            legacy_entry = symbols.get(item["code"], {})
            if legacy_entry.get("exchange") == item["exchange"]:
                entry = legacy_entry
        file_path = root / str(entry.get("file", f"{item['code']}.csv"))
        available = bool(entry) and file_path.exists()
        records.append({
            "instrument_id": item["instrument_id"],
            "code": item["code"],
            "name": item["name"],
            "exchange": item["exchange"],
            "asset_type": item["asset_type"],
            "available": available,
            "rows": int(entry.get("rows", 0)) if available else 0,
            "first_date": entry.get("first_date", "") if available else "",
            "last_date": entry.get("last_date", "") if available else "",
            "updated_at": entry.get("updated_at", "") if available else "",
            "version_count": len(entry.get("versions", [])) if available else 0,
            "sha256": entry.get("sha256", "") if available else "",
        })

    total = len(records)
    available_count = sum(row["available"] for row in records)
    return {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "universe_count": total,
        "available_count": available_count,
        "missing_count": total - available_count,
        "coverage_ratio": available_count / total if total else 0.0,
        "instruments": records,
    }


def ingest_tdx_payload_batch(
    payload_dir: str | Path,
    data_dir: str | Path,
    *,
    universe: str | Path | pd.DataFrame | None = None,
    adjustment: str = "前复权",
    only_files: list[str] | None = None,
    parent_job_id: str | None = None,
) -> dict[str, Any]:
    """Ingest saved connector payloads with per-file failure isolation."""
    payload_root = Path(payload_dir).expanduser()
    store_root = Path(data_dir).expanduser()
    if not payload_root.is_dir():
        raise ValueError(f"通达信 payload 目录不存在：{payload_root}")

    universe_by_code = {}
    if universe is not None:
        selected = load_tdx_universe(universe)
        universe_by_code = {}
        for row in selected.to_dict("records"):
            universe_by_code.setdefault(row["code"], []).append(row)

    files = sorted(
        path for path in payload_root.iterdir()
        if path.is_file() and path.suffix.lower() in {".json", ".txt"}
    )
    if only_files is not None:
        requested = set(only_files)
        files = [path for path in files if path.name in requested]
    if not files:
        raise ValueError("payload 目录中没有符合条件的 .json 或 .txt 文件。")

    job_id = uuid.uuid4().hex
    started_at = datetime.now().astimezone().isoformat(timespec="seconds")
    items: list[dict[str, Any]] = []

    for payload_path in files:
        try:
            raw_payload = payload_path.read_text(encoding="utf-8-sig")
            _, payload_meta = parse_kline_payload(raw_payload)
            raw_code = str(payload_meta.get("code", "")).strip().upper()
            code = _normalize_code(raw_code)
            candidates = universe_by_code.get(code, [])
            exchange_hint = next(
                (market for market in ("SH", "SZ", "BJ")
                 if raw_code.startswith(market + ".") or raw_code.endswith("." + market)),
                None,
            )
            setcode_hint = str(payload_meta.get("setcode", "")).strip()
            if exchange_hint:
                candidates = [row for row in candidates if row["exchange"] == exchange_hint]
            if setcode_hint and any(row["setcode"] for row in candidates):
                candidates = [
                    row for row in candidates if str(row["setcode"]) == setcode_hint
                ]
            if universe_by_code and not candidates:
                raise ValueError(f"证券代码 {code} 不在本次导入的证券清单中。")
            if len(candidates) > 1:
                raise ValueError(
                    f"证券代码 {code} 在证券清单中对应多个市场，请在 payload Code 中提供交易所前缀，"
                    "或提供可区分的 SetCode。"
                )
            instrument = candidates[0] if candidates else None
            summary = apply_tdx_payload(
                raw_payload,
                code=code,
                name=instrument["name"] if instrument else None,
                exchange=instrument["exchange"] if instrument else None,
                asset_type=instrument["asset_type"] if instrument else None,
                setcode=instrument["setcode"] if instrument and instrument["setcode"] else None,
                adjustment=adjustment,
                data_dir=store_root,
            )
            items.append({
                "file": payload_path.name,
                "code": code,
                "name": summary["name"],
                "status": "success",
                "mode": summary["mode"],
                "rows": summary["rows"],
                "rows_added": summary["rows_added"],
                "rows_updated": summary["rows_updated"],
            })
        except Exception as exc:  # noqa: BLE001 - isolate malformed payloads per security
            items.append({
                "file": payload_path.name,
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
            })

    succeeded = sum(item["status"] == "success" for item in items)
    finished_at = datetime.now().astimezone().isoformat(timespec="seconds")
    report = {
        "job_id": job_id,
        "job_type": "tdx_payload_batch_ingest",
        "parent_job_id": parent_job_id,
        "status": "completed" if succeeded == len(items) else "partial" if succeeded else "failed",
        "started_at": started_at,
        "finished_at": finished_at,
        "payload_dir": str(payload_root),
        "data_dir": str(store_root),
        "adjustment": adjustment,
        "total": len(items),
        "succeeded": succeeded,
        "failed": len(items) - succeeded,
        "items": items,
    }
    _atomic_json(store_root / "jobs" / f"{job_id}.json", report)
    return report


def list_tdx_jobs(data_dir: str | Path, limit: int = 20) -> list[dict[str, Any]]:
    """Return newest persisted batch-ingestion reports."""
    if limit < 1:
        raise ValueError("limit 必须大于 0。")
    job_dir = Path(data_dir).expanduser() / "jobs"
    if not job_dir.exists():
        return []
    reports = []
    paths = sorted(job_dir.glob("*.json"), key=lambda path: path.stat().st_mtime, reverse=True)
    for path in paths:
        try:
            reports.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError):
            continue
        if len(reports) >= limit:
            break
    return reports



def retry_failed_tdx_job(
    data_dir: str | Path,
    job_id: str,
    *,
    universe: str | Path | pd.DataFrame | None = None,
    adjustment: str | None = None,
) -> dict[str, Any]:
    """Retry only failed payload files from a persisted batch job."""
    root = Path(data_dir).expanduser()
    report_path = root / "jobs" / f"{job_id}.json"
    if not report_path.exists():
        raise ValueError(f"找不到批量任务：{job_id}")
    try:
        previous = json.loads(report_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"批量任务记录损坏：{job_id}") from exc
    failed_files = [
        item["file"] for item in previous.get("items", [])
        if item.get("status") == "failed" and item.get("file")
    ]
    if not failed_files:
        raise ValueError(f"任务 {job_id} 没有可重试的失败文件。")
    payload_root = Path(previous.get("payload_dir", "")).expanduser()
    if not payload_root.is_dir():
        raise ValueError("原始 payload 目录已不存在，无法自动重试。")
    return ingest_tdx_payload_batch(
        payload_root,
        root,
        universe=universe,
        adjustment=adjustment or previous.get("adjustment", "前复权"),
        only_files=failed_files,
        parent_job_id=job_id,
    )
