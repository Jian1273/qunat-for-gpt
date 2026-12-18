"""Ingest a raw 通达信 (tdx-connector) K-line payload into the local store.

The 通达信 connector performs initialization and incremental updates by calling
``tdx_kline`` (period="4" for daily bars, tqFlag="1" for 前复权). Save the raw
tool output to a file and pass it here:

    python scripts/sync_tdx_data.py --payload 600519_kline.txt --code 600519 \
        --name 贵州茅台 --setcode 1 --adjustment 前复权

The first import initializes ``data/tdx/{code}.csv``; later imports merge only
new or revised bars and record the update in ``data/tdx/manifest.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from quantlab.tdx_store import (
    apply_tdx_payload,
    get_tdx_manifest,
    list_tdx_instruments,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="将通达信连接器 K 线结果写入本地行情快照")
    parser.add_argument("--payload", help="保存 tdx_kline 原始返回内容的文件路径")
    parser.add_argument("--code", help="6 位 A 股代码，例如 600519（默认取返回内容中的 Code）")
    parser.add_argument("--name", help="证券简称，例如 贵州茅台")
    parser.add_argument("--setcode", help="通达信市场代码：1=沪市，0=深市")
    parser.add_argument(
        "--adjustment",
        default="前复权",
        choices=["前复权", "不复权", "后复权"],
        help="价格复权口径（默认前复权，对应 tqFlag=1）",
    )
    parser.add_argument("--store-dir", default=str(ROOT / "data" / "tdx"), help="本地快照目录")
    parser.add_argument("--list", action="store_true", help="仅打印当前快照清单")
    args = parser.parse_args()

    store_dir = Path(args.store_dir)
    if args.list:
        print(json.dumps(list_tdx_instruments(store_dir), ensure_ascii=False, indent=2))
        return 0
    if not args.payload:
        parser.error("需要 --payload 或 --list")
    payload_path = Path(args.payload)
    if not payload_path.exists():
        parser.error(f"找不到文件：{payload_path}")
    summary = apply_tdx_payload(
        payload_path.read_text(encoding="utf-8"),
        code=args.code,
        name=args.name,
        setcode=args.setcode,
        adjustment=args.adjustment,
        data_dir=store_dir,
    )
    manifest = get_tdx_manifest(store_dir)
    print(json.dumps({"result": summary, "provider": manifest.get("provider")}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
