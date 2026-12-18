# QuantLab · 量化研究工作台

一个以研究可信度为优先的 Python 量化平台起点：行情接入、策略信号、带交易成本的历史回测、绩效评估和尾部风险诊断都在一个可复现的工作流中完成。

> 当前版本为研究 / 教育用途，不连接券商、不执行实盘订单，也不构成投资建议。历史回测不代表未来表现。

## 功能

- **行情层**：通达信连接器提供沪深 A 股日线，负责本地快照的数据初始化和增量更新；同时支持 CSV 导入、字段标准化和可重复的模拟数据。
- **策略实验室**：双均线趋势、RSI 均值回归、时间序列动量、买入并持有。
- **回测引擎**：信号下一根 bar 执行，避免同 bar 前视；根据仓位变化扣除手续费和滑点。
- **绩效分析**：累计收益、CAGR、波动率、Sharpe、Sortino、最大回撤、Calmar、盈利日占比和盈利因子。
- **成本稳健性**：固定策略信号，对 0×、0.5×、1×、1.5×、2× 和 3× 成本情景进行压力测试，比较收益、Sharpe、回撤和换手。
- **风险分析**：历史 VaR / CVaR、最差单日、滚动波动率、滚动 Sharpe 和回撤。
- **Walk-forward**：滚动训练窗口内选参，下一段非重叠窗口做样本外验证；参数更新时连续计算仓位变更与交易成本。
- **多资产组合**：可直接使用通达信本地快照中的全部标的，也可上传多资产收盘价矩阵；下一可用收盘价执行、自然权重漂移、现金残余、按实际换手扣费和等权买入持有基准。
- **工作台**：净值对比、持仓 / 信号检查、样本外验证、组合分析和结果 CSV 导出。
- **工程化**：pytest 测试、Ruff lint、GitHub Actions、Docker 镜像。

## 快速开始

需要 Python 3.10 或更高版本。

```bash
git clone https://github.com/Jian1273/qunat-for-gpt.git
cd qunat-for-gpt
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
streamlit run app.py
```

打开 Streamlit 显示的本地地址。默认行情来源为 **通达信连接器**，读取仓库内置的 `data/tdx` 本地快照（五只示例 A 股的前复权日线，2021-03-15 至 2026-12-18，每只 1400 根，可直接在左侧选择代码和日期范围）；也可切换为上传 CSV 或内置模拟数据。

## 通达信连接器数据源（初始化与增量更新）

平台的主行情来源为**通达信连接器**（tdx-connector MCP）：连接器负责行情数据的**初始化**和**增量更新**，QuantLab 只读取本地快照 `data/tdx/`，因此工作台可以在没有连接器凭证的沙箱 / 容器中离线运行。

- **本地快照结构**：`data/tdx/{code}.csv`（`date,open,high,low,close,volume,amount`）与 `data/tdx/manifest.json`。清单记录提供方、复权口径、行数、起止日期、文件 SHA-256、最近收盘价、初始化时间、最近更新时间、更新次数以及最近一次更新的模式和新增 / 修订行数。
- **当前内置快照**：`600519 贵州茅台`、`000858 五粮液`、`601318 中国平安`、`600036 招商银行`、`300750 宁德时代`，均为通达信 `tdx_kline` 日线（`period="4"`）、前复权（`tqFlag="1"`），每只 1400 根（2021-03-15 至 2026-12-18），由连接器分页拉取后一次初始化写入。成交量沿用通达信 `Rows.Volume` 原始口径，未做二次换算。
- **初始化**：连接器调用 `tdx_kline` 获取历史日线（单次上限 700 根，可用 `startxh` 分页），将原始返回保存为文件后通过同步脚本写入快照：

```bash
python scripts/sync_tdx_data.py --payload 600519_kline.txt --code 600519 \
    --name 贵州茅台 --setcode 1 --adjustment 前复权 --store-dir data/tdx
```

- **增量更新**：再次调用 `tdx_kline`（例如 `wantNum=10` 拉取最近几根日线，无需全量重拉），用同一脚本导入即可。首次写入某代码时清单标记为 `initialized`；随后每次写入标记为 `incremental`：按交易日期去重，新日期追加、已有日期以最新返回修订（保持可复现的修订口径），并在清单中累计 `update_count` 与最近一次新增 / 修订行数。重复导入同一批数据是幂等的（新增 0、修订 0）。
- **在代码中读取**：

```python
from quantlab.tdx_store import load_tdx_data, list_tdx_instruments, upsert_tdx_bars

instruments = list_tdx_instruments("data/tdx")
bars = load_tdx_data("600519", start="2024-01-01", end="2026-12-18", data_dir="data/tdx")
print(bars.attrs["provider"], bars.attrs["updated_at"], bars.attrs["last_update"])
```

- **部署**：`Dockerfile` 会把 `data/tdx` 一并打包进镜像；可用环境变量 `QUANTLAB_TDX_DIR` 覆盖快照目录。工作台“数据与方法”页展示当前快照清单及每只标的的更新次数。
- 通达信前复权因子口径与其他行情软件可能存在差异；请固定快照与抓取时间，不要混合不同提供商的复权序列。示例股票池仅用于验证数据管线，不代表无幸存者偏差的全市场股票池。

## CSV 格式

至少需要日期和收盘价列，建议提供完整 OHLCV：

| Date | Open | High | Low | Close | Volume |
|---|---:|---:|---:|---:|---:|
| 2024-01-02 | 100 | 102 | 99 | 101 | 1200000 |

日期列也可使用 Datetime / Timestamp；列名不区分大小写。缺少 Open / High / Low 时会用 Close 补齐，缺少 Volume 时设为 0。

## Docker

```bash
docker build -t quantlab .
docker run --rm -p 8501:8501 quantlab
```

镜像会打包 `data/tdx` 通达信本地快照；如需使用其他快照目录，可挂载卷并设置 `QUANTLAB_TDX_DIR`。

## Walk-forward 样本外验证

```python
from quantlab.data import load_yahoo_data
from quantlab.walkforward import run_walk_forward

bars = load_yahoo_data("SPY", "2015-01-01", "2025-01-01")
result = run_walk_forward(
    bars,
    strategy="ma_cross",
    param_grid={"fast": [10, 20, 30], "slow": [40, 60, 90]},
    train_size=252,
    test_size=63,
    commission_bps=5,
    slippage_bps=2,
)
print(result.metrics)
print(result.folds)
```

每个训练窗口结束后才会选择该窗口的参数，并应用于其后的测试窗口。测试窗口相邻且不重叠；目标信号由收盘价生成并延后一根日线生效。训练窗口仅用于选参，不计入 OOS 汇总绩效。窗口边界的目标仓位变更会进入组合换手成本。

## 交易成本敏感性

工作台的“成本敏感性”页在固定信号、样本和执行规则的前提下，将当前单边手续费与滑点同时按 0×、0.5×、1×、1.5×、2× 和 3× 缩放，重新运行回测并比较累计收益、CAGR、Sharpe、最大回撤、盈利因子与累计换手。该诊断用于识别策略对交易成本假设的脆弱程度；压力情景不是实际成交成本预测，也不能替代涨跌停、停牌、冲击成本和税费建模。

## 多资产组合回测

```python
import pandas as pd
from quantlab.portfolio import run_portfolio_backtest

prices = pd.read_csv("close_prices.csv", index_col="Date", parse_dates=True)
weights = pd.DataFrame(1 / len(prices.columns), index=prices.index, columns=prices.columns)
result = run_portfolio_backtest(prices, weights, commission_bps=5, slippage_bps=2)
print(result.metrics)
```

价格矩阵每列一个资产；权重矩阵使用相同资产列，每一行代表信号日收盘后生成的一次再平衡指令。指令映射到严格晚于信号时间的下一个可用价格日收盘执行，执行后的新仓位用于之后的收盘到收盘收益区间。收益按区间结束日标记，仓位与换手按执行日标记；最后一根没有后续价格区间的信号不计入。两次再平衡之间，资产持仓随价格自然漂移，不会每天被静默重置。引擎只允许非负权重，目标总仓位不能超过 100%，未配置资金按零收益现金处理。再平衡成本按漂移后实际权重与新目标权重之差计算。

## 回测约定与限制

1. 策略在 t 日收盘后计算信号，仓位从 t+1 日开盘开始生效。
2. 收益使用 open-to-next-open；因此不会把入场开盘前已经发生的隔夜跳空计入新仓位收益。收益按区间结束日标记，最后一根没有后续开盘价的区间不计入。若输入数据没有 Open 列，数据标准化层会用 Close 作为 Open 代理。
3. 仓位为 0 到 1 的多头敞口。
4. 每次仓位变化按换手乘以（手续费 bps + 滑点 bps）扣费。
5. 买入持有基准不扣交易成本；当前无风险利率按 0 处理。
6. 不包含盘中撮合、涨跌停 / 停牌、税费、借券、杠杆、资金费率、冲击成本、组合约束和交易所日历差异。
7. 指标基于样本估计；短样本、参数搜索和幸存者偏差会导致过拟合风险。

## 测试与代码质量

```bash
pytest
ruff check src app.py tests
```

## 路线图

- **下一阶段**：自定义多资产权重策略、波动率目标、风险平价、行业与因子归因。
- **研究质量**：交易级别归因、参数稳定性热力图、Bootstrap / Monte Carlo、组合级 Walk-forward。
- **数据治理**：缓存 / 复权校验、交易日历、数据版本、供应商适配器和质量报告。
- **实盘前置**：纸面交易、订单状态机、限额 / 熔断、审计日志、密钥管理和人工审批；通过独立验收前不启用真实资金交易。

欢迎在 Issues 中提交需求和数据源适配建议。
