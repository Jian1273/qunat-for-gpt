"""QuantLab Streamlit research workbench."""

from __future__ import annotations

import os
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from quantlab.data import make_demo_data, normalize_ohlcv
from quantlab.diagnostics import cost_sensitivity_analysis
from quantlab.engine import run_backtest
from quantlab.portfolio import run_portfolio_backtest
from quantlab.risk import risk_summary, rolling_risk_frame
from quantlab.strategies import generate_signal
from quantlab.tdx_store import list_tdx_instruments, load_tdx_data
from quantlab.walkforward import run_walk_forward

DATA_SOURCE_TDX = "通达信连接器"
TDX_DATA_DIR = Path(
    os.environ.get("QUANTLAB_TDX_DIR", str(Path(__file__).resolve().parent / "data" / "tdx"))
)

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

try:
    tdx_instruments = list_tdx_instruments(TDX_DATA_DIR)
    tdx_store_error = ""
except (OSError, ValueError) as error:
    tdx_instruments = []
    tdx_store_error = str(error)

with st.sidebar:
    st.header("研究配置")
    data_source = st.radio(
        "行情来源",
        [DATA_SOURCE_TDX, "上传 CSV", "内置模拟数据"],
        index=0,
    )
    symbol = "DEMO"
    start_date = end_date = None
    uploaded_file = None
    tdx_instrument: dict[str, Any] | None = None
    if data_source == DATA_SOURCE_TDX:
        if not tdx_instruments:
            st.error(
                tdx_store_error
                or "未找到通达信本地数据快照，请先通过通达信连接器执行数据初始化。"
            )
            st.stop()
        instrument_labels = {
            f"{item['code']} · {item.get('name') or item['code']}": item
            for item in tdx_instruments
        }
        selected_label = st.selectbox("标的（通达信日线）", list(instrument_labels))
        tdx_instrument = instrument_labels[selected_label]
        symbol = tdx_instrument["code"]
        available_start = pd.Timestamp(tdx_instrument["first_date"]).date()
        available_end = pd.Timestamp(tdx_instrument["last_date"]).date()
        default_start = max(
            available_start,
            min(available_end, date.today() - timedelta(days=365 * 4)),
        )
        start_date = st.date_input(
            "开始日期",
            value=default_start,
            min_value=available_start,
            max_value=available_end,
        )
        end_date = st.date_input(
            "结束日期（含）",
            value=available_end,
            min_value=available_start,
            max_value=available_end,
        )
        updated_label = str(tdx_instrument.get("updated_at", ""))[:10]
        st.caption(
            f"数据源：通达信连接器 · {tdx_instrument.get('adjustment', '前复权')}日线 · "
            f"本地快照 {int(tdx_instrument.get('rows', 0)):,} 根 · 更新于 {updated_label}"
        )
    elif data_source == "上传 CSV":
        uploaded_file = st.file_uploader("上传日线 CSV", type=["csv"])
    else:
        symbol = (
            st.text_input("数据标签", value="DEMO", key="symbol_demo").strip().upper() or "DEMO"
        )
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
    st.divider()
    wf_train_size = st.number_input("Walk-forward 训练长度（日）", min_value=30, max_value=2000, value=252, step=21)
    wf_test_size = st.number_input("Walk-forward 测试长度（日）", min_value=2, max_value=500, value=63, step=21)
    st.caption("修改参数后，当前策略回测会自动重新计算。")


@st.cache_data(show_spinner=False, ttl=900)
def get_tdx(symbol_value: str, start_value: date, end_value: date) -> pd.DataFrame:
    return load_tdx_data(
        symbol_value,
        start=start_value.isoformat(),
        end=end_value.isoformat(),
        data_dir=TDX_DATA_DIR,
    )


@st.cache_data(show_spinner=False)
def get_demo(symbol_value: str) -> pd.DataFrame:
    return make_demo_data(symbol=symbol_value)


if data_source == DATA_SOURCE_TDX and start_date >= end_date:
    st.error("开始日期必须早于结束日期。")
    st.stop()

try:
    with st.spinner("正在准备行情数据…"):
        if data_source == DATA_SOURCE_TDX:
            market_data = get_tdx(symbol, start_date, end_date)
            source_label = (
                f"通达信连接器 · {symbol} {tdx_instrument.get('name', '')} · "
                f"{tdx_instrument.get('adjustment', '前复权')}日线"
            )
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
elif data_source == DATA_SOURCE_TDX:
    last_update = tdx_instrument.get("last_update", {})
    if last_update.get("mode") == "incremental":
        added_rows = int(last_update.get("rows_added", 0))
        update_note = f"最近一次由通达信连接器增量更新，新增 {added_rows} 根日线"
    else:
        update_note = "数据由通达信连接器初始化"
    st.caption(
        f"数据源：{source_label} · {market_data.index.min().date()} 至 "
        f"{market_data.index.max().date()} · {len(market_data):,} 根日线 · {update_note}"
    )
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

overview, risk_tab, signals_tab, walk_forward_tab, portfolio_tab, costs_tab, methodology_tab = st.tabs(
    ["绩效与净值", "风险诊断", "信号与持仓", "Walk-forward 样本外", "多资产组合", "成本敏感性", "数据与方法"]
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


with walk_forward_tab:
    st.subheader("滚动样本外验证")
    st.markdown(
        "每个测试窗口只使用此前训练窗口选择参数；测试区间彼此不重叠，"
        "仓位与换手成本跨参数更新点连续衔接。该结果用于研究验证，不等同于实盘成交。"
    )
    wf_param_grids = {
        "双均线趋势": {"fast": [10, 20, 30], "slow": [40, 60, 90]},
        "RSI 均值回归": {"period": [10, 14, 20], "entry": [25, 30], "exit": [50, 55, 60]},
        "时间序列动量": {"lookback": [20, 40, 60, 90], "threshold": [0.0, 0.02]},
        "买入并持有": {},
    }
    candidate_grid = wf_param_grids[strategy_name]
    candidate_count = 1
    for candidate_values in candidate_grid.values():
        candidate_count *= len(candidate_values)
    st.caption(
        f"训练窗口：{int(wf_train_size)} 根日线 · "
        f"测试窗口：{int(wf_test_size)} 根日线 · "
        f"训练目标：Sharpe 比率 · 参数组合：{candidate_count} 组"
    )
    if len(market_data) < int(wf_train_size + wf_test_size):
        st.warning("当前数据长度不足以形成一个完整的训练 + 测试窗口，请缩短窗口或换用更长历史数据。")
    elif st.button("运行 Walk-forward 验证", type="primary", key="run_walk_forward"):
        try:
            with st.spinner("正在逐窗训练、选择参数并计算样本外收益…"):
                wf_result = run_walk_forward(
                    market_data,
                    strategy_map[strategy_name],
                    param_grid=wf_param_grids[strategy_name],
                    train_size=int(wf_train_size),
                    test_size=int(wf_test_size),
                    initial_capital=float(initial_capital),
                    commission_bps=float(commission_bps),
                    slippage_bps=float(slippage_bps),
                )
            wm = wf_result.metrics
            wb = wf_result.benchmark_metrics
            w1, w2, w3, w4 = st.columns(4)
            w1.metric("样本外累计收益", fmt_pct(wm["total_return"]))
            w2.metric("样本外 CAGR", fmt_pct(wm["cagr"]))
            w3.metric("样本外 Sharpe", fmt_num(wm["sharpe"]))
            w4.metric("样本外最大回撤", fmt_pct(wm["max_drawdown"]))
            st.caption(f"等权买入持有基准累计收益：{fmt_pct(wb['total_return'])}")
            wf_chart = pd.DataFrame(
                {
                    "Walk-forward 策略": wf_result.equity / initial_capital,
                    "等权买入持有": wf_result.benchmark_equity / initial_capital,
                }
            )
            st.line_chart(wf_chart, height=300)
            st.subheader("逐窗口参数与样本外表现")
            st.dataframe(wf_result.folds, use_container_width=True)
            st.download_button(
                "下载 Walk-forward 明细 CSV",
                data=wf_result.folds.to_csv(index=False).encode("utf-8-sig"),
                file_name=f"{symbol or 'quantlab'}_walk_forward_folds.csv",
                mime="text/csv",
            )
        except (ValueError, KeyError, TypeError) as error:
            st.error(f"Walk-forward 验证失败：{error}")
    else:
        st.info("点击上方按钮执行滚动样本外验证。参数选择只使用每个测试窗口之前的数据。")

with portfolio_tab:
    st.subheader("多资产组合回测")
    st.markdown(
        "选择通达信本地快照中的全部标的，或上传宽表格式的日收盘价 CSV（每列一个资产，"
        "日期列使用 Date / Datetime / Timestamp）。当前演示采用每日等权目标配置；"
        "信号在当日收盘后生成，于下一可用收盘价执行，并在之后的收盘到收盘区间持有。"
        "组合引擎支持自定义再平衡日、现金仓位和按持仓漂移计算的换手成本。"
    )
    portfolio_source = st.radio(
        "组合行情来源",
        [DATA_SOURCE_TDX, "上传 CSV"],
        horizontal=True,
        key="portfolio_source",
    )
    prices_matrix: pd.DataFrame | None = None
    if portfolio_source == DATA_SOURCE_TDX:
        st.caption("使用通达信本地快照中的全部标的收盘价，按共同交易日对齐后等权配置。")
        if len(tdx_instruments) < 2:
            st.info("通达信本地快照至少需要两只标的才能构建多资产组合。")
        else:
            try:
                close_frame = pd.DataFrame(
                    {
                        f"{item['code']} {item.get('name') or item['code']}": load_tdx_data(
                            item["code"], data_dir=TDX_DATA_DIR
                        )["close"]
                        for item in tdx_instruments
                    }
                ).dropna(how="any")
                if len(close_frame) < 2:
                    raise ValueError("标的之间共同交易日不足，无法构建多资产组合。")
                prices_matrix = close_frame
            except (ValueError, KeyError, TypeError) as error:
                st.error(f"通达信组合数据加载失败：{error}")
    else:
        portfolio_file = st.file_uploader(
            "上传多资产收盘价矩阵 CSV",
            type=["csv"],
            key="portfolio_prices_csv",
        )
        if portfolio_file is None:
            st.info("示例格式：Date, AAPL, MSFT, SPY。需要至少两个交易日和一个资产。")
        else:
            try:
                raw_prices = pd.read_csv(portfolio_file)
                date_column = next(
                    (
                        column
                        for column in raw_prices.columns
                        if str(column).strip().lower() in {"date", "datetime", "timestamp"}
                    ),
                    None,
                )
                if date_column is None:
                    raise ValueError("CSV 必须包含 Date、Datetime 或 Timestamp 日期列。")
                uploaded_prices = raw_prices.set_index(date_column)
                uploaded_prices.index = pd.to_datetime(uploaded_prices.index, errors="coerce")
                if uploaded_prices.index.isna().any():
                    raise ValueError("CSV 日期列存在无法识别的日期。")
                if uploaded_prices.shape[1] == 0:
                    raise ValueError("CSV 至少需要一个资产价格列。")
                prices_matrix = uploaded_prices
            except (ValueError, KeyError, TypeError) as error:
                st.error(f"组合数据解析失败：{error}")

    if prices_matrix is not None:
        try:
            equal_weights = pd.DataFrame(
                1.0 / len(prices_matrix.columns),
                index=prices_matrix.index,
                columns=prices_matrix.columns,
            )
            portfolio_result = run_portfolio_backtest(
                prices_matrix,
                equal_weights,
                initial_capital=float(initial_capital),
                commission_bps=float(commission_bps),
                slippage_bps=float(slippage_bps),
            )
            pm = portfolio_result.metrics
            p1, p2, p3, p4 = st.columns(4)
            p1.metric("组合累计收益", fmt_pct(pm["total_return"]))
            p2.metric("组合 CAGR", fmt_pct(pm["cagr"]))
            p3.metric("Sharpe", fmt_num(pm["sharpe"]))
            p4.metric("最大回撤", fmt_pct(pm["max_drawdown"]))
            portfolio_chart = pd.DataFrame(
                {
                    "多资产组合": portfolio_result.equity / initial_capital,
                    "等权买入持有": portfolio_result.benchmark / initial_capital,
                }
            )
            st.line_chart(portfolio_chart, height=300)
            st.caption(
                f"平均实际仓位：{fmt_pct(pm['average_exposure'])} · "
                f"累计换手：{fmt_num(pm['cumulative_turnover'])} · "
                f"资产数：{prices_matrix.shape[1]}"
            )
            st.subheader("实际资产权重")
            st.line_chart(portfolio_result.weights, height=240)
            portfolio_export = pd.DataFrame(
                {
                    "equity": portfolio_result.equity,
                    "benchmark": portfolio_result.benchmark,
                    "daily_return": portfolio_result.returns,
                    "turnover": portfolio_result.turnover,
                    "drawdown": portfolio_result.drawdown,
                }
            ).join(portfolio_result.weights.add_prefix("weight_"))
            st.download_button(
                "下载组合回测明细 CSV",
                data=portfolio_export.to_csv(index_label="date").encode("utf-8-sig"),
                file_name="quantlab_portfolio_backtest.csv",
                mime="text/csv",
            )
        except (ValueError, KeyError, TypeError) as error:
            st.error(f"组合回测失败：{error}")

with costs_tab:
    st.subheader("交易成本压力测试")
    st.markdown(
        "保持同一组策略信号与执行规则不变，只放大或缩小手续费和滑点。"
        "这能帮助判断策略收益是否依赖过于乐观的成交成本。"
    )
    cost_multipliers = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]
    try:
        sensitivity = cost_sensitivity_analysis(
            market_data,
            signal,
            commission_bps=float(commission_bps),
            slippage_bps=float(slippage_bps),
            initial_capital=float(initial_capital),
            multipliers=cost_multipliers,
        )
        display_sensitivity = sensitivity.copy()
        for column in ("total_return", "cagr", "max_drawdown"):
            display_sensitivity[column] = display_sensitivity[column].map(
                lambda value: f"{value:.2%}"
            )
        for column in ("sharpe", "profit_factor", "turnover"):
            display_sensitivity[column] = display_sensitivity[column].map(
                lambda value: "∞" if value == float("inf") else f"{value:.2f}"
            )
        st.dataframe(display_sensitivity, use_container_width=True)
        st.subheader("成本倍数与累计收益")
        st.line_chart(sensitivity["total_return"].rename("累计收益"), height=260)
        st.caption(
            f"1× 基准假设：单边手续费 {commission_bps:.1f} bps，"
            f"单边滑点 {slippage_bps:.1f} bps。3× 情景用于压力测试，"
            "不是对真实交易成本的预测。"
        )
        st.download_button(
            "下载成本敏感性 CSV",
            data=sensitivity.to_csv().encode("utf-8-sig"),
            file_name=f"{symbol or 'quantlab'}_cost_sensitivity.csv",
            mime="text/csv",
        )
    except (ValueError, KeyError, TypeError) as error:
        st.error(f"成本敏感性分析失败：{error}")

with methodology_tab:
    st.subheader("回测约定")
    st.markdown(
        """
        - **无未来函数**：信号由当日收盘价计算，实际仓位在下一根日线生效。
        - **交易成本**：仓位变化时按换手 ×（手续费 + 滑点）扣费，成交成本在持有期收益前扣除；成本敏感性页对成本倍数进行压力测试。
        - **收益口径**：日线收盘到收盘收益；当前引擎为多头 / 空仓模型，目标仓位范围 0–100%。
        - **基准**：单资产基准为买入并持有；组合基准为等权初始配置后自然漂移，两者均不扣基准交易成本。
        - **Walk-forward**：每个滚动训练窗仅用训练期指标选参，紧接其后的非重叠测试窗计算 OOS 收益；持仓和窗口边界换手成本连续计算。
        - **组合约束**：组合权重信号在信号日收盘后生成，于下一可用收盘价执行；之后的收盘到收盘收益标记在区间结束日，仓位 / 换手使用执行日索引。最后一根没有后续价格区间的信号不计入。只支持非负权重，总仓位不超过 100%；现金收益率为 0。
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
    if tdx_instruments:
        st.subheader("通达信数据快照（连接器维护）")
        st.caption("数据初始化与增量更新均由通达信连接器完成；工作台只读取本地快照。")
        snapshot_frame = pd.DataFrame(
            [
                {
                    "代码": item["code"],
                    "名称": item.get("name", ""),
                    "复权": item.get("adjustment", ""),
                    "行数": item.get("rows", 0),
                    "起始日期": item.get("first_date", ""),
                    "结束日期": item.get("last_date", ""),
                    "最近更新": item.get("updated_at", ""),
                    "更新次数": item.get("update_count", 0),
                }
                for item in tdx_instruments
            ]
        )
        st.dataframe(snapshot_frame, use_container_width=True, hide_index=True)

st.divider()
st.markdown(
    '<p class="muted">QuantLab v0.2 · 研究与教育用途。历史回测不代表未来表现；上线实盘前必须完成独立验证、风控审计和券商模拟环境测试。</p>',
    unsafe_allow_html=True,
)
