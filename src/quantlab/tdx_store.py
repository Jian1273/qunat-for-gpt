"""Local market-data store populated by the Tongdaxin (通达信) connector.

The 通达信 connector is responsible for both data initialization and incremental
updates: raw ``tdx_kline`` payloads are parsed, validated and merged into one
CSV file per symbol plus a ``manifest.json`` under the store directory. The
Streamlit workbench only reads this local snapshot, so it can run in sandboxes
that have no connector credentials.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Final

import pandas as pd

from .data import normalize_ohlcv

PROVIDER_NAME: Final[str] = "通达信连接器"
SOURCE_ENDPOINT: Final[str] = "tdx-connector MCP · tdx_kline"
MANIFEST_FILENAME: Final[str] = "manifest.json"
SCHEMA_VERSION: Final[int] = 2
STORE_COLUMNS: Final[tuple[str, ...]] = (
    "open",
    "high",
    "low",
    "close",
    "volume",
    "amount",
)
VOLUME_UNIT_NOTE: Final[str] = "通达信 Rows.Volume 原始口径（未做二次换算）"


def default_store_dir() -> Path:
    """Return the TDX snapshot directory (``QUANTLAB_TDX_DIR`` overrides)."""
    env_dir = os.environ.get("QUANTLAB_TDX_DIR")
    if env_dir:
        return Path(env_dir).expanduser()
    return Path.cwd() / "data" / "tdx"


def _resolve_dir(data_dir: str | Path | None) -> Path:
    return Path(data_dir).expanduser() if data_dir is not None else default_store_dir()


def normalize_tdx_code(code: str | int) -> str:
    """Normalize an A-share code to six digits (``sh.600519`` → ``600519``)."""
    if isinstance(code, int):
        text = f"{code:06d}"
    else:
        text = str(code).strip().upper()
    for prefix in ("SH.", "SZ.", "BJ."):
        text = text.removeprefix(prefix)
    for suffix in (".SH", ".SZ", ".BJ"):
        text = text.removesuffix(suffix)
    if len(text) != 6 or not text.isdigit():
        raise ValueError("通达信 A 股代码必须是 6 位数字，例如 600519、000858 或 300750。")
    return text


def _now(timestamp: str | None = None) -> str:
    if timestamp:
        return timestamp
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _clean_bars(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a validated OHLCV + amount frame with a sorted DatetimeIndex."""
    candidate = frame.copy()
    if "date" in candidate.columns:
        candidate["date"] = pd.to_datetime(candidate["date"], errors="coerce")
        candidate = candidate.dropna(subset=["date"]).set_index("date")
    else:
        candidate.index = pd.to_datetime(candidate.index, errors="coerce")
    candidate = candidate[~candidate.index.isna()].sort_index()
    candidate = candidate[~candidate.index.duplicated(keep="last")]

    amount = pd.Series(0.0, index=candidate.index, dtype=float)
    if "amount" in candidate.columns:
        amount = pd.to_numeric(candidate["amount"], errors="coerce").fillna(0.0).clip(lower=0.0)
    clean = normalize_ohlcv(candidate)
    clean["amount"] = amount.reindex(clean.index).fillna(0.0).astype(float)
    return clean.loc[:, list(STORE_COLUMNS)]


def parse_kline_payload(payload: str | dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Parse a raw ``tdx_kline`` connector result into bars and metadata.

    Accepts a decoded dict or the raw text returned by the connector, which may
    contain a one-line summary before the JSON body and MCP App metadata after
    it. Raises ``ValueError`` when the connector returned no rows.
    """
    if isinstance(payload, str):
        start = payload.find("{")
        if start < 0:
            raise ValueError("通达信 K 线返回内容中没有 JSON 数据。")
        try:
            decoded, _ = json.JSONDecoder().raw_decode(payload[start:])
        except json.JSONDecodeError as exc:
            raise ValueError(f"通达信 K 线返回内容无法解析：{exc}") from exc
        data = decoded
    elif isinstance(payload, dict):
        data = payload
    else:
        raise TypeError("不支持的通达信 K 线返回格式。")

    rows = data.get("Rows") if isinstance(data, dict) else None
    if not isinstance(rows, list) or not rows:
        raise ValueError("通达信 K 线接口返回空数据。")

    records = [
        {
            "date": row.get("Data"),
            "open": row.get("Open"),
            "high": row.get("High"),
            "low": row.get("Low"),
            "close": row.get("Close"),
            "volume": row.get("Volume", 0),
            "amount": row.get("Amount", 0),
        }
        for row in rows
    ]
    frame = pd.DataFrame.from_records(records)
    frame["date"] = pd.to_datetime(frame["date"], format="%Y%m%d", errors="coerce")
    if frame["date"].isna().any():
        raise ValueError("通达信 K 线中存在无法识别的交易日期。")
    bars = _clean_bars(frame.set_index("date"))
    if bars.empty:
        raise ValueError("通达信 K 线清洗后没有有效数据。")

    attach = data.get("AttachInfo") or {}
    meta = {
        "code": str(data.get("Code", "")).strip(),
        "name": str(attach.get("Name", "")).strip(),
        "hq_date": str(attach.get("HqDate", "")).strip(),
        "row_count": len(rows),
        "setcode": str(data.get("SetCode", attach.get("SetCode", ""))).strip(),
    }
    return bars, meta


def _read_store_file(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, parse_dates=["date"])
    if frame.empty:
        raise ValueError(f"通达信数据文件为空：{path.name}")
    return _clean_bars(frame.set_index("date"))


def _empty_manifest() -> dict[str, Any]:
    return {
        "provider": PROVIDER_NAME,
        "source": SOURCE_ENDPOINT,
        "schema_version": SCHEMA_VERSION,
        "volume_unit": VOLUME_UNIT_NOTE,
        "symbols": {},
        "identity_schema": "exchange.code.asset_type",
    }


def _read_manifest(store_dir: Path) -> dict[str, Any]:
    path = store_dir / MANIFEST_FILENAME
    if not path.exists():
        return _empty_manifest()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"通达信数据清单损坏：{exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("symbols", {}), dict):
        raise ValueError("通达信数据清单格式不正确。")  # noqa: TRY004
    data.setdefault("symbols", {})
    data.setdefault("identity_schema", "legacy.code")
    return data


def _write_manifest(store_dir: Path, manifest: dict[str, Any]) -> None:
    path = store_dir / MANIFEST_FILENAME
    tmp_path = path.with_suffix(".json.tmp")
    tmp_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp_path, path)


def get_tdx_manifest(data_dir: str | Path | None = None) -> dict[str, Any]:
    """Return the parsed store manifest (an empty skeleton when absent)."""
    return _read_manifest(_resolve_dir(data_dir))


def list_tdx_instruments(data_dir: str | Path | None = None) -> list[dict[str, Any]]:
    """List symbols that are available in the local TDX snapshot."""
    store_dir = _resolve_dir(data_dir)
    manifest = _read_manifest(store_dir)
    instruments: list[dict[str, Any]] = []
    for code, entry in manifest["symbols"].items():
        file_name = str(entry.get("file", f"{code}.csv"))
        if not (store_dir / file_name).exists():
            continue
        item = dict(entry)
        item.setdefault("code", code.split(".")[1] if code.count(".") == 2 else code)
        item.setdefault("instrument_id", code)
        instruments.append(item)
    return instruments


def upsert_tdx_bars(
    code: str | int,
    bars: pd.DataFrame,
    *,
    name: str | None = None,
    exchange: str | None = None,
    asset_type: str | None = None,
    setcode: str | int | None = None,
    adjustment: str = "前复权",
    data_dir: str | Path | None = None,
    timestamp: str | None = None,
) -> dict[str, Any]:
    """Merge bars into the store: first write initializes, later writes are incremental.

    Existing dates are overwritten by the incoming row (restatements win), new
    dates are appended, and the manifest records the mode and row counts.
    """
    symbol = normalize_tdx_code(code)
    exchange_key = exchange.upper() if exchange else None
    asset_key = asset_type.lower() if asset_type else None
    if bool(exchange_key) != bool(asset_key):
        raise ValueError("exchange 与 asset_type 必须同时提供。")
    if exchange_key and exchange_key not in {"SH", "SZ", "BJ"}:
        raise ValueError("exchange 仅支持 SH、SZ、BJ。")
    if asset_key and (not asset_key.replace("_", "").isalnum() or not asset_key.isascii()):
        raise ValueError("asset_type 只能包含 ASCII 字母、数字和下划线。")
    if adjustment not in {"前复权", "不复权", "后复权"}:
        raise ValueError("不支持的复权口径。")
    instrument_id = f"{exchange_key}.{symbol}.{asset_key}" if exchange_key else symbol
    store_dir = _resolve_dir(data_dir)
    store_dir.mkdir(parents=True, exist_ok=True)
    incoming = _clean_bars(bars)
    if incoming.empty:
        raise ValueError("待写入的通达信行情为空。")

    file_name = f"{instrument_id}.csv"
    path = store_dir / file_name
    manifest = _read_manifest(store_dir)
    if not exchange_key and any(
        key != symbol and item.get("code", key) == symbol
        for key, item in manifest["symbols"].items()
    ):
        raise ValueError(
            f"{symbol} 已存在复合证券身份，请同时指定 exchange 和 asset_type 后再更新。"
        )
    previous_entry = dict(manifest["symbols"].get(instrument_id, {}))
    legacy_path = None
    if not previous_entry and exchange_key:
        legacy = manifest["symbols"].get(symbol)
        if legacy and legacy.get("exchange", exchange_key) == exchange_key:
            previous_entry = dict(legacy)
            legacy_path = store_dir / str(legacy.get("file", f"{symbol}.csv"))
    previous_source = path if path.exists() else legacy_path
    previous = _read_store_file(previous_source) if previous_source and previous_source.exists() else None
    if previous is not None and previous_entry.get("adjustment", adjustment) != adjustment:
        raise ValueError(
            "同一证券快照不能混合不同复权口径；请为不同复权口径使用独立数据目录。"
        )

    if previous is None:
        mode = "initialized"
        rows_added = len(incoming)
        rows_updated = 0
        combined = incoming.copy()
    else:
        mode = "incremental"
        added_index = incoming.index.difference(previous.index)
        overlap = incoming.index.intersection(previous.index)
        changed = (
            incoming.loc[overlap, list(STORE_COLUMNS)].round(6)
            != previous.loc[overlap, list(STORE_COLUMNS)].round(6)
        ).any(axis=1)
        rows_added = len(added_index)
        rows_updated = int(changed.sum())
        combined = pd.concat([previous, incoming])
        combined = combined[~combined.index.duplicated(keep="last")].sort_index()

    tmp_path = path.with_suffix(".csv.tmp")
    combined.to_csv(tmp_path, date_format="%Y-%m-%d", float_format="%.6f")
    os.replace(tmp_path, path)

    now = _now(timestamp)
    previous_count = int(previous_entry.get("update_count", 0))
    entry: dict[str, Any] = {
        "code": symbol,
        "exchange": exchange_key or previous_entry.get("exchange"),
        "asset_type": asset_key or previous_entry.get("asset_type"),
        "instrument_id": instrument_id,
        "name": name or previous_entry.get("name") or symbol,
        "setcode": (
            str(setcode) if setcode is not None else previous_entry.get("setcode")
        ),
        "adjustment": adjustment or previous_entry.get("adjustment") or "前复权",
        "file": file_name,
        "rows": len(combined),
        "first_date": combined.index.min().strftime("%Y-%m-%d"),
        "last_date": combined.index.max().strftime("%Y-%m-%d"),
        "last_close": round(float(combined["close"].iloc[-1]), 6),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "initialized_at": previous_entry.get("initialized_at", now),
        "updated_at": now,
        "update_count": previous_count + 1,
        "last_update": {
            "mode": mode,
            "rows_added": rows_added,
            "rows_updated": rows_updated,
            "at": now,
        },
    }
    # Immutable point-in-time copy of every successful dataset state.
    version_dir = store_dir / "versions" / instrument_id
    version_dir.mkdir(parents=True, exist_ok=True)
    version_stamp = "".join(char if char.isalnum() or char in "-_." else "-" for char in now)
    version_name = f"{version_stamp}-{entry['sha256'][:12]}.csv"
    version_path = version_dir / version_name
    version_tmp = version_path.with_suffix(".csv.tmp")
    version_tmp.write_bytes(path.read_bytes())
    os.replace(version_tmp, version_path)
    entry["versions"] = list(previous_entry.get("versions", [])) + [str(version_path.relative_to(store_dir))]

    symbols = dict(manifest["symbols"])
    if legacy_path is not None:
        symbols.pop(symbol, None)
    symbols[instrument_id] = entry
    manifest.update(
        {
            "provider": PROVIDER_NAME,
            "identity_schema": (
                "exchange.code.asset_type"
                if exchange_key and not any(key == symbol for key in manifest["symbols"])
                else "legacy.code"
                if not exchange_key and not any("." in key for key in manifest["symbols"])
                else "mixed"
            ),
            "source": SOURCE_ENDPOINT,
            "schema_version": SCHEMA_VERSION,
            "volume_unit": VOLUME_UNIT_NOTE,
            "updated_at": now,
            "symbols": symbols,
        }
    )
    _write_manifest(store_dir, manifest)

    summary = dict(entry)
    summary["mode"] = mode
    summary["rows_added"] = rows_added
    summary["rows_updated"] = rows_updated
    return summary


def apply_tdx_payload(
    payload: str | dict[str, Any],
    *,
    code: str | int | None = None,
    name: str | None = None,
    setcode: str | int | None = None,
    exchange: str | None = None,
    asset_type: str | None = None,
    adjustment: str = "前复权",
    data_dir: str | Path | None = None,
    timestamp: str | None = None,
) -> dict[str, Any]:
    """Parse one ``tdx_kline`` payload and upsert it into the local store."""
    bars, meta = parse_kline_payload(payload)
    symbol = normalize_tdx_code(code or meta["code"])
    return upsert_tdx_bars(
        symbol,
        bars,
        name=name or meta["name"] or None,
        setcode=setcode,
        exchange=exchange,
        asset_type=asset_type,
        adjustment=adjustment,
        data_dir=data_dir,
        timestamp=timestamp,
    )


def load_tdx_data(
    code: str | int,
    start: str | None = None,
    end: str | None = None,
    data_dir: str | Path | None = None,
    *,
    exchange: str | None = None,
    asset_type: str | None = None,
    version: str | None = None,
) -> pd.DataFrame:
    """Load an instrument snapshot; resolve legacy code-only calls when unambiguous."""
    symbol = normalize_tdx_code(code)
    store_dir = _resolve_dir(data_dir)
    manifest = _read_manifest(store_dir)
    if exchange and asset_type:
        instrument_id = f"{exchange.upper()}.{symbol}.{asset_type.lower()}"
    elif exchange or asset_type:
        raise ValueError("exchange 与 asset_type 必须同时提供。")
    else:
        matches = [
            key for key, item in manifest["symbols"].items()
            if item.get("code", key) == symbol
        ]
        if len(matches) > 1:
            raise ValueError(f"{symbol} 对应多个证券，请指定 exchange 和 asset_type。")
        instrument_id = matches[0] if matches else symbol

    entry = manifest["symbols"].get(instrument_id, {})
    if version is not None:
        versions = entry.get("versions", [])
        candidates = [item for item in versions if Path(item).name == version]
        if not candidates:
            raise ValueError(f"未找到数据版本：{version}")
        path = store_dir / candidates[-1]
        expected_hash = path.stem.rsplit("-", 1)[-1]
        actual_hash = hashlib.sha256(path.read_bytes()).hexdigest()[:12] if path.exists() else ""
        if actual_hash != expected_hash:
            raise ValueError(f"数据版本校验失败：{version}")
    else:
        path = store_dir / str(entry.get("file", f"{instrument_id}.csv"))
    if not path.exists():
        raise ValueError(f"通达信本地数据中未找到 {instrument_id}，请先初始化该标的。")

    bars = _read_store_file(path)
    if start is not None:
        bars = bars.loc[bars.index >= pd.Timestamp(start)]
    if end is not None:
        bars = bars.loc[bars.index <= pd.Timestamp(end)]
    if bars.empty:
        raise ValueError(f"{instrument_id} 在所选日期范围内没有行情数据。")

    data = bars.loc[:, ["open", "high", "low", "close", "volume"]].copy()
    data.attrs.update({
        "provider": PROVIDER_NAME,
        "symbol": symbol,
        "instrument_id": instrument_id,
        "name": entry.get("name", symbol),
        "exchange": entry.get("exchange"),
        "asset_type": entry.get("asset_type"),
        "setcode": entry.get("setcode"),
        "adjustment": entry.get("adjustment", "前复权"),
        "volume_unit": VOLUME_UNIT_NOTE,
        "updated_at": entry.get("updated_at", ""),
        "update_count": entry.get("update_count", 0),
        "last_update": entry.get("last_update", {}),
        "version": Path(path).name if version is not None else None,
    })
    return data
"""Local market-data store populated by the Tongdaxin (通达信) connector.

The 通达信 connector is responsible for both data initialization and incremental
updates: raw ``tdx_kline`` payloads are parsed, validated and merged into one
CSV file per symbol plus a ``manifest.json`` under the store directory. The
Streamlit workbench only reads this local snapshot, so it can run in sandboxes
that have no connector credentials.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Final

import pandas as pd

from .data import normalize_ohlcv

PROVIDER_NAME: Final[str] = "通达信连接器"
SOURCE_ENDPOINT: Final[str] = "tdx-connector MCP · tdx_kline"
MANIFEST_FILENAME: Final[str] = "manifest.json"
SCHEMA_VERSION: Final[int] = 2
STORE_COLUMNS: Final[tuple[str, ...]] = (
    "open",
    "high",
    "low",
    "close",
    "volume",
    "amount",
)
VOLUME_UNIT_NOTE: Final[str] = "通达信 Rows.Volume 原始口径（未做二次换算）"


def default_store_dir() -> Path:
    """Return the TDX snapshot directory (``QUANTLAB_TDX_DIR`` overrides)."""
    env_dir = os.environ.get("QUANTLAB_TDX_DIR")
    if env_dir:
        return Path(env_dir).expanduser()
    return Path.cwd() / "data" / "tdx"


def _resolve_dir(data_dir: str | Path | None) -> Path:
    return Path(data_dir).expanduser() if data_dir is not None else default_store_dir()


def normalize_tdx_code(code: str | int) -> str:
    """Normalize an A-share code to six digits (``sh.600519`` → ``600519``)."""
    if isinstance(code, int):
        text = f"{code:06d}"
    else:
        text = str(code).strip().upper()
    for prefix in ("SH.", "SZ.", "BJ."):
        text = text.removeprefix(prefix)
    for suffix in (".SH", ".SZ", ".BJ"):
        text = text.removesuffix(suffix)
    if len(text) != 6 or not text.isdigit():
        raise ValueError("通达信 A 股代码必须是 6 位数字，例如 600519、000858 或 300750。")
    return text


def _now(timestamp: str | None = None) -> str:
    if timestamp:
        return timestamp
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _clean_bars(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a validated OHLCV + amount frame with a sorted DatetimeIndex."""
    candidate = frame.copy()
    if "date" in candidate.columns:
        candidate["date"] = pd.to_datetime(candidate["date"], errors="coerce")
        candidate = candidate.dropna(subset=["date"]).set_index("date")
    else:
        candidate.index = pd.to_datetime(candidate.index, errors="coerce")
    candidate = candidate[~candidate.index.isna()].sort_index()
    candidate = candidate[~candidate.index.duplicated(keep="last")]

    amount = pd.Series(0.0, index=candidate.index, dtype=float)
    if "amount" in candidate.columns:
        amount = pd.to_numeric(candidate["amount"], errors="coerce").fillna(0.0).clip(lower=0.0)
    clean = normalize_ohlcv(candidate)
    clean["amount"] = amount.reindex(clean.index).fillna(0.0).astype(float)
    return clean.loc[:, list(STORE_COLUMNS)]


def parse_kline_payload(payload: str | dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Parse a raw ``tdx_kline`` connector result into bars and metadata.

    Accepts a decoded dict or the raw text returned by the connector, which may
    contain a one-line summary before the JSON body and MCP App metadata after
    it. Raises ``ValueError`` when the connector returned no rows.
    """
    if isinstance(payload, str):
        start = payload.find("{")
        if start < 0:
            raise ValueError("通达信 K 线返回内容中没有 JSON 数据。")
        try:
            decoded, _ = json.JSONDecoder().raw_decode(payload[start:])
        except json.JSONDecodeError as exc:
            raise ValueError(f"通达信 K 线返回内容无法解析：{exc}") from exc
        data = decoded
    elif isinstance(payload, dict):
        data = payload
    else:
        raise TypeError("不支持的通达信 K 线返回格式。")

    rows = data.get("Rows") if isinstance(data, dict) else None
    if not isinstance(rows, list) or not rows:
        raise ValueError("通达信 K 线接口返回空数据。")

    records = [
        {
            "date": row.get("Data"),
            "open": row.get("Open"),
            "high": row.get("High"),
            "low": row.get("Low"),
            "close": row.get("Close"),
            "volume": row.get("Volume", 0),
            "amount": row.get("Amount", 0),
        }
        for row in rows
    ]
    frame = pd.DataFrame.from_records(records)
    frame["date"] = pd.to_datetime(frame["date"], format="%Y%m%d", errors="coerce")
    if frame["date"].isna().any():
        raise ValueError("通达信 K 线中存在无法识别的交易日期。")
    bars = _clean_bars(frame.set_index("date"))
    if bars.empty:
        raise ValueError("通达信 K 线清洗后没有有效数据。")

    attach = data.get("AttachInfo") or {}
    meta = {
        "code": str(data.get("Code", "")).strip(),
        "name": str(attach.get("Name", "")).strip(),
        "hq_date": str(attach.get("HqDate", "")).strip(),
        "row_count": len(rows),
    }
    return bars, meta


def _read_store_file(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, parse_dates=["date"])
    if frame.empty:
        raise ValueError(f"通达信数据文件为空：{path.name}")
    return _clean_bars(frame.set_index("date"))


def _empty_manifest() -> dict[str, Any]:
    return {
        "provider": PROVIDER_NAME,
        "source": SOURCE_ENDPOINT,
        "schema_version": SCHEMA_VERSION,
        "volume_unit": VOLUME_UNIT_NOTE,
        "symbols": {},
        "identity_schema": "exchange.code.asset_type",
    }


def _read_manifest(store_dir: Path) -> dict[str, Any]:
    path = store_dir / MANIFEST_FILENAME
    if not path.exists():
        return _empty_manifest()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"通达信数据清单损坏：{exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("symbols", {}), dict):
        raise ValueError("通达信数据清单格式不正确。")  # noqa: TRY004
    data.setdefault("symbols", {})
    data.setdefault("identity_schema", "legacy.code")
    return data


def _write_manifest(store_dir: Path, manifest: dict[str, Any]) -> None:
    path = store_dir / MANIFEST_FILENAME
    tmp_path = path.with_suffix(".json.tmp")
    tmp_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp_path, path)


def get_tdx_manifest(data_dir: str | Path | None = None) -> dict[str, Any]:
    """Return the parsed store manifest (an empty skeleton when absent)."""
    return _read_manifest(_resolve_dir(data_dir))


def list_tdx_instruments(data_dir: str | Path | None = None) -> list[dict[str, Any]]:
    """List symbols that are available in the local TDX snapshot."""
    store_dir = _resolve_dir(data_dir)
    manifest = _read_manifest(store_dir)
    instruments: list[dict[str, Any]] = []
    for code, entry in manifest["symbols"].items():
        file_name = str(entry.get("file", f"{code}.csv"))
        if not (store_dir / file_name).exists():
            continue
        item = dict(entry)
        item["code"] = code
        instruments.append(item)
    return instruments


def upsert_tdx_bars(
    code: str | int,
    bars: pd.DataFrame,
    *,
    name: str | None = None,
    exchange: str | None = None,
    asset_type: str | None = None,
    setcode: str | int | None = None,
    adjustment: str = "前复权",
    data_dir: str | Path | None = None,
    timestamp: str | None = None,
) -> dict[str, Any]:
    """Merge bars into the store: first write initializes, later writes are incremental.

    Existing dates are overwritten by the incoming row (restatements win), new
    dates are appended, and the manifest records the mode and row counts.
    """
    symbol = normalize_tdx_code(code)
    exchange_key = exchange.upper() if exchange else None
    asset_key = asset_type.lower() if asset_type else None
    if bool(exchange_key) != bool(asset_key):
        raise ValueError("exchange 与 asset_type 必须同时提供。")
    instrument_id = f"{exchange_key}.{symbol}.{asset_key}" if exchange_key else symbol
    store_dir = _resolve_dir(data_dir)
    store_dir.mkdir(parents=True, exist_ok=True)
    incoming = _clean_bars(bars)
    if incoming.empty:
        raise ValueError("待写入的通达信行情为空。")

    file_name = f"{instrument_id}.csv"
    path = store_dir / file_name
    manifest = _read_manifest(store_dir)
    previous_entry = dict(manifest["symbols"].get(instrument_id, {}))
    if not previous_entry and exchange_key:
        legacy = manifest["symbols"].get(symbol)
        if legacy and legacy.get("exchange", exchange_key) == exchange_key:
            previous_entry = dict(legacy)
    previous = _read_store_file(path) if path.exists() else None

    if previous is None:
        mode = "initialized"
        rows_added = len(incoming)
        rows_updated = 0
        combined = incoming.copy()
    else:
        mode = "incremental"
        added_index = incoming.index.difference(previous.index)
        overlap = incoming.index.intersection(previous.index)
        changed = (
            incoming.loc[overlap, list(STORE_COLUMNS)].round(6)
            != previous.loc[overlap, list(STORE_COLUMNS)].round(6)
        ).any(axis=1)
        rows_added = len(added_index)
        rows_updated = int(changed.sum())
        combined = pd.concat([previous, incoming])
        combined = combined[~combined.index.duplicated(keep="last")].sort_index()

    tmp_path = path.with_suffix(".csv.tmp")
    combined.to_csv(tmp_path, date_format="%Y-%m-%d", float_format="%.6f")
    os.replace(tmp_path, path)

    now = _now(timestamp)
    previous_count = int(previous_entry.get("update_count", 0))
    entry: dict[str, Any] = {
        "code": symbol,
        "exchange": exchange_key or previous_entry.get("exchange"),
        "asset_type": asset_key or previous_entry.get("asset_type"),
        "instrument_id": instrument_id,
        "name": name or previous_entry.get("name") or symbol,
        "setcode": (
            str(setcode) if setcode is not None else previous_entry.get("setcode")
        ),
        "adjustment": adjustment or previous_entry.get("adjustment") or "前复权",
        "file": file_name,
        "rows": len(combined),
        "first_date": combined.index.min().strftime("%Y-%m-%d"),
        "last_date": combined.index.max().strftime("%Y-%m-%d"),
        "last_close": round(float(combined["close"].iloc[-1]), 6),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "initialized_at": previous_entry.get("initialized_at", now),
        "updated_at": now,
        "update_count": previous_count + 1,
        "last_update": {
            "mode": mode,
            "rows_added": rows_added,
            "rows_updated": rows_updated,
            "at": now,
        },
    }
    # Immutable point-in-time copy of every successful dataset state.
    version_dir = store_dir / "versions" / instrument_id
    version_dir.mkdir(parents=True, exist_ok=True)
    version_name = f"{now.replace(chr(58), chr(45))}-{entry[chr(115)+chr(104)+chr(97)+chr(50)+chr(53)+chr(54)][:12]}.csv"
    version_path = version_dir / version_name
    version_tmp = version_path.with_suffix(".csv.tmp")
    version_tmp.write_bytes(path.read_bytes())
    os.replace(version_tmp, version_path)
    entry["versions"] = list(previous_entry.get("versions", [])) + [str(version_path.relative_to(store_dir))]

    manifest.update(
        {
            "provider": PROVIDER_NAME,
            "identity_schema": "exchange.code.asset_type" if exchange_key else manifest.get("identity_schema", "legacy.code"),
            "source": SOURCE_ENDPOINT,
            "schema_version": SCHEMA_VERSION,
            "volume_unit": VOLUME_UNIT_NOTE,
            "updated_at": now,
            "symbols": {**manifest["symbols"], instrument_id: entry},
        }
    )
    _write_manifest(store_dir, manifest)

    summary = dict(entry)
    summary["mode"] = mode
    summary["rows_added"] = rows_added
    summary["rows_updated"] = rows_updated
    return summary


def apply_tdx_payload(
    payload: str | dict[str, Any],
    *,
    code: str | int | None = None,
    name: str | None = None,
    setcode: str | int | None = None,
    exchange: str | None = None,
    asset_type: str | None = None,
    adjustment: str = "前复权",
    data_dir: str | Path | None = None,
    timestamp: str | None = None,
) -> dict[str, Any]:
    """Parse one ``tdx_kline`` payload and upsert it into the local store."""
    bars, meta = parse_kline_payload(payload)
    symbol = normalize_tdx_code(code or meta["code"])
    return upsert_tdx_bars(
        symbol,
        bars,
        name=name or meta["name"] or None,
        setcode=setcode,
        exchange=exchange,
        asset_type=asset_type,
        adjustment=adjustment,
        data_dir=data_dir,
        timestamp=timestamp,
    )


def load_tdx_data(
    code: str | int,
    start: str | None = None,
    end: str | None = None,
    data_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Load a symbol from the TDX store with an inclusive date filter."""
    symbol = normalize_tdx_code(code)
    store_dir = _resolve_dir(data_dir)
    path = store_dir / f"{symbol}.csv"
    if not path.exists():
        raise ValueError(f"通达信本地数据中未找到 {symbol}，请先通过通达信连接器初始化该标的。")

    bars = _read_store_file(path)
    if start is not None:
        bars = bars.loc[bars.index >= pd.Timestamp(start)]
    if end is not None:
        bars = bars.loc[bars.index <= pd.Timestamp(end)]
    if bars.empty:
        raise ValueError(f"{symbol} 在所选日期范围内没有行情数据。")

    entry = _read_manifest(store_dir)["symbols"].get(symbol, {})
    data = bars.loc[:, ["open", "high", "low", "close", "volume"]].copy()
    data.attrs.update(
        {
            "provider": PROVIDER_NAME,
            "symbol": symbol,
            "name": entry.get("name", symbol),
            "setcode": entry.get("setcode"),
            "adjustment": entry.get("adjustment", "前复权"),
            "volume_unit": VOLUME_UNIT_NOTE,
            "updated_at": entry.get("updated_at", ""),
            "update_count": entry.get("update_count", 0),
            "last_update": entry.get("last_update", {}),
        }
    )
    return data
