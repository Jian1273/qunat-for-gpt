"""QuantLab Streamlit research workbench."""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import streamlit as st

from quantlab.data import load_yahoo_data, make_demo_data, normalize_ohlcv
from quantlab.engine import run_backtest
from quantlab.risk import risk_summary, rolling_risk_frame
from quantlab.strategies import generate_signal

st.set_page_config(page_title="QuantLab | 量化研究工作台", page_icon="📈", layout="wide")

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.6rem; padding-bottom: 2.5rem;}
    [data-testid="stMetric"] {background: rgba(128,128,128,.07); padding: 14px 16px; border-radius: 12px;}
    .muted {opacity: .72; font-size: .88rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("📈 QuantLab 量化研究工作台")
st.caption("从行情数据、策略假设到可复现回测与风险诊断。研究工具，不构成投资建议。")

with st.sidebar:
    st.header("研究配置")
    data_source = st.radio("行情来源", ["Yahoo Finance", "内置模拟数据", "上传 CSV"], index=1)
    symbol = st.text_input("标的代码 / 数据标签", value="DEMO").strip().upper()
    if data_source == "Yahoo Finance":
        today = date.today()
        start_date = st.date_input("开始日期", value=today - timedelta(days=365 * 5))
        end_date = st.date_input("结束日期（不含）", value=today)
    else:
        start_date = end_date = None
    uploaded_file = None
    if data_source == "上传 CSV":
        uploaded_file = st.file_uploader("上传日线 CSV", type=["csv"])
    st.divider()
    strategy_name = st.selectbox(
        "策略",
        ["双均线趋势", "RSI 均值回归", "时间序列动量", "买入并持有"],
    )
    params: dict[str, float | int] = {}
    if strategy_name == "双均线趋势":
        params["fast"] = st.number_input("快线周期", min_value=2, max_value=200, value=20)
        params["slow"] = st.number_input("慢线周期", min_value=3, max_value=400, value=60)
    elif strategy_name == "RSI 均值回归":
        params["period"] = st.number_input("RSI 周期", min_value=2, max_value=60, value=14)
        params["entry"] = st.slider("超卖入场阈值", 5, 45, 30)
        params["exit"] = st.slider("离场阈值", 40, 90, 55)
    elif strategy_name == "时间序列动量":
        params["lookback"] = st.number_input("动量回看周期", min_value=2, max_value=250, value=60)
        params["threshold"] = st.number_input("动量阈值", min_value=-0.5, max_value=0.5, value=0.0, step=0.01, format="%.2f")
    st.divider()
    initial_capital = st.number_input("初始资金", min_value=1_000.0, max_value=100_000_000.0, value=100_000.0, step=10_000.0)
    commission_bps = st.number_input("单边手续费（bps）", min_value=0.0, max_value=100.0, value=5.0, step=1.0)
    slippage_bps = st.number_input("单边滑点（bps）", min_value=0.0, max_value=100.0, value=2.0, step=1.0)
    st.caption("修改参数后，回测结果会自动重新计算。")


@st.cache_data(show_spinner=False, ttl=900)
def get_yahoo(symbol_value: str, start_value: date, end_value: date) -> pd.DataFrame:
    return load_yahoo_data(symbol_value, start_value.isoformat(), end_value.isoformat())


@st.cache_data(show_spinner=False)
def get_demo(symbol_value: str) -> pd.DataFrame:
    return make_demo_data(symbol=symbol_value)



if data_source == "Yahoo Finance" and start_date >= end_date:
    st.error("开始日期必须早于结束日期。")
    st.stop()

try:
    with st.spinner("正在准备行情数据…"):
        if data_source == "Yahoo Finance":
            market_data = get_yahoo(symbol, start_date, end_date)
            source_label = "Yahoo Finance · 调整后日线"
        elif data_source == "上传 CSV":
            if uploaded_file is None:
                st.info("请在左侧上传 CSV。CSV 至少需要 Date 与 Close 列。")
                st.stop()
            market_data = normalize_ohlcv(pd.read_csv(uploaded_file))
            source_label = f"用户上传 · {uploaded_file.name}"
        else:
            market_data = get_demo(symbol or "DEMO")
            source_label = "内置模拟行情 · 非真实市场数据"
except Exception as error:  # noqa: BLE001 - provider/network errors are surfaced at the UI boundary
    st.error(f"行情加载失败：{error}")
    st.stop()

if len(market_data) < 30:
    st.warning("当前样本少于 30 根日线，统计结果可能不稳定。")

strategy_map = {
    "双均线趋势": "ma_cross",
    "RSI 均值回归": "rsi_reversion",
    "时间序列动量": "momentum",
    "买入并持有": "buy_hold",
}

try:
    signal = generate_signal(market_data, strategy_map[strategy_name], params)
    result = run_backtest(
        market_data,
        signal,
        initial_capital=float(initial_capital),
        commission_bps=float(commission_bps),
        slippage_bps=float(slippage_bps),
    )
except (ValueError, KeyError, TypeError) as error:
    st.error(f"策略或回测参数错误：{error}")
    st.stop()

if data_source == "内置模拟数据":
    st.warning("当前使用的是可重复生成的模拟数据，仅用于验证平台功能，不代表真实行情或可交易结果。")
elif data_source == "Yahoo Finance":
    st.caption(f"数据源：{source_label} · {symbol}")
else:
    st.caption(f"数据源：{source_label}")

m = result.metrics
fmt_pct = lambda value: f"{value:.2%}"
fmt_num = lambda value: f"{value:.2f}"

k1, k2, k3, k4, k5, k6 = st.columns(6)
k1.metric("累计收益", fmt_pct(m["total_return"]))
k2.metric("年化收益 CAGR", fmt_pct(m["cagr"]))
k3.metric("夏普比率", fmt_num(m["sharpe"]))
k4.metric("最大回撤", fmt_pct(m["max_drawdown"]))
k5.metric("年化波动率", fmt_pct(m["annual_volatility"]))
k6.metric("交易次数", f'{result.trade_count:,}')

overview, risk_tab, signals_tab, methodology_tab = st.tabs(
    ["绩效与净值", "风险诊断", "信号与持仓", "数据与方法"]
)

with overview:
    left, right = st.columns([2, 1])
    with left:
        st.subheader("策略净值 vs 买入持有")
        chart = pd.DataFrame(
            {
                "策略": result.equity / initial_capital,
                "买入持有": result.benchmark / initial_capital,
            }
        )
        st.line_chart(chart, height=360)
    with right:
        st.subheader("核心绩效")
        metric_rows = [
            ("索提诺比率", fmt_num(m["sortino"])),
            ("卡玛比率", fmt_num(m["calmar"])),
            ("盈利日占比", fmt_pct(m["win_day_ratio"])),
            ("盈利因子（日收益口径）", "∞" if m["profit_factor"] == float("inf") else fmt_num(m["profit_factor"])),
            ("平均仓位", fmt_pct(m["exposure"])),
            ("累计换手（仓位倍数）", fmt_num(m["turnover"])),
            ("基准累计收益", fmt_pct(m["benchmark_return"])),
        ]
        for label, value in metric_rows:
            st.metric(label, value)
    st.subheader("回撤曲线")
    st.area_chart(result.drawdown, height=180)
    export_frame = pd.DataFrame(
        {
            "equity": result.equity,
            "benchmark": result.benchmark,
            "daily_return": result.returns,
            "position": result.positions,
            "turnover": result.turnover,
            "drawdown": result.drawdown,
        }
    )
    st.download_button(
        "下载回测明细 CSV",
        data=export_frame.to_csv(index_label="date").encode("utf-8-sig"),
        file_name=f"{symbol or 'quantlab'}_backtest.csv",
        mime="text/csv",
    )

with risk_tab:
    st.subheader("尾部风险")
    tail = risk_summary(result.returns, confidence=0.95)
    r1, r2, r3, r4 = st.columns(4)
    r1.metric("95% 历史 VaR（日）", fmt_pct(tail["var"]))
    r2.metric("95% 历史 CVaR（日）", fmt_pct(tail["cvar"]))
    r3.metric("最差单日", fmt_pct(tail["worst_day"]))
    r4.metric("最佳单日", fmt_pct(tail["best_day"]))
    st.caption("VaR / CVaR 基于样本历史分位数，是单日损失估计，不代表最大可能损失。")
    risk_frame = rolling_risk_frame(result.returns, result.equity, window=60)
    st.subheader("60 日滚动年化波动率")
    st.line_chart(risk_frame["rolling_volatility"], height=210)
    st.subheader("60 日滚动夏普")
    st.line_chart(risk_frame["rolling_sharpe"], height=210)

with signals_tab:
    st.subheader("策略信号、实际持仓与价格")
    signal_frame = pd.DataFrame(
        {
            "收盘价": market_data["close"],
            "目标信号（收盘后）": signal,
            "实际持仓（下一根 bar 生效）": result.positions,
        }
    )
    st.line_chart(signal_frame, height=340)
    st.dataframe(signal_frame.tail(20), use_container_width=True)

with methodology_tab:
    st.subheader("回测约定")
    st.markdown(
        """
        - **无未来函数**：信号由当日收盘价计算，实际仓位在下一根日线生效。
        - **交易成本**：仓位变化时按换手 ×（手续费 + 滑点）扣费，参数采用单边 bps。
        - **收益口径**：日线收盘到收盘收益；当前引擎为多头 / 空仓模型，目标仓位范围 0–100%。
        - **基准**：同一价格序列的买入并持有，不扣交易成本。
        - **年化口径**：日频收益按 252 个交易日年化；无风险利率暂按 0 处理。
        - **风险边界**：未模拟盘中成交、涨跌停、停牌、融资融券、资金费率、冲击成本和税费。
        """
    )
    st.subheader("当前数据概览")
    st.write(
        {
            "数据源": source_label,
            "样本数量": len(market_data),
            "起始日期": str(market_data.index.min().date()),
            "结束日期": str(market_data.index.max().date()),
            "最新收盘价": float(market_data["close"].iloc[-1]),
            "缺失值数量": int(market_data.isna().sum().sum()),
        }
    )
    st.dataframe(market_data.tail(10), use_container_width=True)

st.divider()
st.markdown(
    '<p class="muted">QuantLab v0.1 · 研究与教育用途。历史回测不代表未来表现；上线实盘前必须完成独立验证、风控审计和券商模拟环境测试。</p>',
    unsafe_allow_html=True,
)
