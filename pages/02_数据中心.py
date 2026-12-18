"""QuantLab data center: local TDX universe and connector-payload ingestion."""
from __future__ import annotations

import os
import uuid
from pathlib import Path

import pandas as pd
import streamlit as st

from quantlab.tdx_universe import (
    build_tdx_coverage_report,
    ingest_tdx_payload_batch,
    list_tdx_jobs,
    load_tdx_universe,
    save_tdx_universe,
    retry_failed_tdx_job,
)

st.set_page_config(page_title="QuantLab | 数据中心", page_icon="🗂️", layout="wide")
st.title("数据中心")
st.caption("管理证券清单、通达信行情快照、批量导入任务与数据覆盖率。")

default_dir = Path(os.environ.get("QUANTLAB_TDX_DIR", Path.cwd() / "data" / "tdx"))
store_dir = Path(st.text_input("本地数据目录", value=str(default_dir))).expanduser()
st.caption("在线行情请求仍由外部 tdx-connector MCP 执行；本页负责导入连接器保存的原始 payload 并管理本地快照。行情文件按 exchange.code.asset_type 独立存储，每次成功更新都会保留不可变版本。")

tab_universe, tab_ingest, tab_status = st.tabs(["证券清单", "批量导入", "覆盖率与任务"])

with tab_universe:
    st.subheader("导入全市场证券清单")
    st.write("CSV 必须包含 code、name、exchange、asset_type；setcode 可选。exchange 使用 SH / SZ / BJ。")
    universe_file = st.file_uploader("上传证券清单 CSV", type=["csv"], key="tdx_universe_csv")
    if universe_file is not None and st.button("校验并保存证券清单", type="primary"):
        try:
            frame = pd.read_csv(universe_file, dtype={"code": str, "setcode": str})
            validated = load_tdx_universe(frame)
            path = save_tdx_universe(validated, store_dir)
            st.success(f"已保存 {len(validated):,} 个证券到 {path}")
            st.dataframe(validated.head(100), use_container_width=True, hide_index=True)
        except Exception as exc:
            st.error(f"证券清单导入失败：{exc}")

    saved_universe = store_dir / "universe.csv"
    if saved_universe.exists():
        try:
            current = load_tdx_universe(saved_universe)
            st.metric("当前证券清单数量", f"{len(current):,}")
            st.dataframe(current.head(100), use_container_width=True, hide_index=True)
        except Exception as exc:
            st.error(f"读取本地证券清单失败：{exc}")

with tab_ingest:
    st.subheader("批量导入通达信连接器 payload")
    st.info(
        "将 tdx_kline 返回的原始文本分别保存为 .json 或 .txt 后上传。"
        "每个文件应包含一个证券的 Code、AttachInfo 和 Rows。当前批量器逐文件处理，"
        "单只失败不会阻断其他证券；重复导入按交易日期幂等合并。"
    )
    payload_files = st.file_uploader(
        "选择多个 payload 文件",
        type=["json", "txt"],
        accept_multiple_files=True,
        key="tdx_payload_files",
    )
    adjustment = st.selectbox("复权口径", ["前复权", "不复权", "后复权"])
    if st.button("开始批量导入", type="primary", disabled=not payload_files):
        try:
            inbox = store_dir / "inbox" / uuid.uuid4().hex
            inbox.mkdir(parents=True, exist_ok=True)
            for uploaded in payload_files:
                target = inbox / Path(uploaded.name).name
                target.write_bytes(uploaded.getvalue())
            universe_path = store_dir / "universe.csv"
            report = ingest_tdx_payload_batch(
                inbox,
                store_dir,
                universe=universe_path if universe_path.exists() else None,
                adjustment=adjustment,
            )
            if report["status"] == "completed":
                st.success(f"批量导入完成：成功 {report['succeeded']} / {report['total']}")
            elif report["status"] == "partial":
                st.warning(f"部分完成：成功 {report['succeeded']}，失败 {report['failed']}")
            else:
                st.error(f"导入失败：{report['failed']} 个文件")
            st.json(report)
        except Exception as exc:
            st.error(f"批量导入任务失败：{exc}")

with tab_status:
    st.subheader("数据覆盖率")
    if st.button("刷新覆盖率"):
        st.rerun()
    universe_path = store_dir / "universe.csv"
    if universe_path.exists():
        try:
            coverage = build_tdx_coverage_report(store_dir)
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("证券总数", f"{coverage['universe_count']:,}")
            c2.metric("已覆盖", f"{coverage['available_count']:,}")
            c3.metric("缺失", f"{coverage['missing_count']:,}")
            c4.metric("覆盖率", f"{coverage['coverage_ratio']:.1%}")
            detail = pd.DataFrame(coverage["instruments"])
            st.dataframe(detail, use_container_width=True, hide_index=True)
        except Exception as exc:
            st.error(f"覆盖率计算失败：{exc}")
    else:
        st.warning("请先导入证券清单，才能计算全市场覆盖率。")

    st.subheader("最近批量任务")
    jobs = list_tdx_jobs(store_dir)
    if jobs:
        summary = pd.DataFrame([
            {
                "任务 ID": job["job_id"],
                "状态": job["status"],
                "总数": job["total"],
                "成功": job["succeeded"],
                "失败": job["failed"],
                "开始时间": job["started_at"],
                "结束时间": job["finished_at"],
            }
            for job in jobs
        ])
        st.dataframe(summary, use_container_width=True, hide_index=True)
        with st.expander("查看最近任务详情"):
            st.json(jobs[0])
        if jobs[0].get("failed", 0) > 0:
            if st.button("重试最近任务中的失败文件", type="primary"):
                try:
                    universe_arg = universe_path if universe_path.exists() else None
                    retry_report = retry_failed_tdx_job(
                        store_dir,
                        jobs[0]["job_id"],
                        universe=universe_arg,
                    )
                    st.success(
                        f"重试完成：成功 {retry_report['succeeded']} / {retry_report['total']}"
                    )
                    st.json(retry_report)
                except Exception as exc:
                    st.error(f"重试失败：{exc}")
    else:
        st.caption("暂无批量导入任务记录。")
