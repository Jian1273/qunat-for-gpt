# QuantLab · 量化研究工作台

一个以研究可信度为优先的 Python 量化平台起点：行情接入、策略信号、带交易成本的历史回测、绩效评估和尾部风险诊断都在一个可复现的工作流中完成。

> 当前版本为研究 / 教育用途，不连接券商、不执行实盘订单，也不构成投资建议。历史回测不代表未来表现。

## 功能

- **行情层**：BaoStock 沪深 A 股真实日线、通达信连接器 payload 本地快照、Yahoo Finance 日线、CSV 导入、字段标准化和可重复的模拟数据。
- **策略实验室**：双均线趋势、RSI 均值回归、时间序列动量、买入并持有。
- **回测引擎**：信号下一根 bar 执行，避免同 bar 前视；根据仓位变化扣除手续费和滑点。
- **绩效分析**：累计收益、CAGR、波动率、Sharpe、Sortino、最大回撤、Calmar、盈利日占比和盈利因子。
- **成本稳健性**：固定策略信号，对 0×、0.5×、1×、1.5×、2× 和 3× 成本情景进行压力测试，比较收益、Sharpe、回撤和换手。
- **风险分析**：历史 VaR / CVaR、最差单日、滚动波动率、滚动 Sharpe 和回撤。
- **Walk-forward**：滚动训练窗口内选参，下一段非重叠窗口做样本外验证；参数更新时连续计算仓位变更与交易成本。
- **多资产组合**：多资产收盘价矩阵、下一可用收盘价执行、自然权重漂移、现金残余、按实际换手扣费和等权买入持有基准。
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

打开 Streamlit 显示的本地地址。默认使用内置模拟行情；选择 BaoStock A股 可直接查询沪深股票至少三年以上的日线（例如 600519、000858、601318、600036、300750），选择前复权或不复权；也可用 Yahoo Finance 或上传 CSV。BaoStock 为可选依赖，需要先安装 pip install -e ".[cn-data]"。

## A 股真实历史数据（BaoStock）

安装数据依赖：pip install -e ".[cn-data]"。

平台数据源支持 6 位沪深 A 股代码，例如 600519（贵州茅台）、000858（五粮液）、601318（中国平安）、600036（招商银行）、300750（宁德时代）。可以选择前复权（adjustflag=2）或不复权（adjustflag=3）。成交量单位为股，成交额单位为人民币元。

下载可复现的真实样本（默认从 2023-01-01 到运行日）：

    pip install -e ".[dev,cn-data]"
    python scripts/fetch_a_share_history.py --start-date 2023-01-01 --output-dir data/real_a_share
    QUANTLAB_REAL_DATA_DIR=data/real_a_share pytest tests/test_real_data.py
    python scripts/analyze_a_share_backtests.py --data-dir data/real_a_share --output data/real_a_share/backtest_report.json

下载器保存每只股票的前复权和不复权日线、沪深 300 指数日线，以及包含提供方、复权标记、行数、起止日期和文件 SHA-256 的 manifest。实测报告包括贵州茅台的买入持有、双均线、RSI、动量策略，滚动样本外 Walk-forward，五只股票月度等权组合和沪深 300 基准。GitHub Actions 会定期（工作日 UTC 09:15）抓取真实行情，也可手动触发；每次下载后运行真实行情集成测试、生成 JSON 绩效报告，并保留行情与报告为 30 天有效的 Actions artifact。代码 push / PR 的真实数据验证由主 CI 单独执行，避免重复请求行情服务。BaoStock 前复权因子/口径与其他行情软件可能存在差异；请固定快照与抓取时间，不要混合不同提供商的复权序列。当前示例股票池是用于验证数据管线的固定样本，不代表无幸存者偏差的全市场股票池。

## 通达信全市场数据中心（首期批量导入）

当前分支已恢复并扩展通达信连接器数据落盘能力。数据中心页面位于 Streamlit「数据中心」，支持导入证券清单、批量上传已保存的 tdx_kline JSON/TXT payload、逐证券失败隔离、仅重试失败文件、幂等增量合并、任务报告、数据版本校验和覆盖率统计。

证券清单 CSV 必须包含：

| 字段 | 说明 | 示例 |
|---|---|---|
| code | 六位证券代码，保留前导零 | 000858 |
| name | 证券简称 | 五粮液 |
| exchange | SH / SZ / BJ | SZ |
| asset_type | 资产类别 | stock |
| setcode | 通达信市场代码，可选 | 0 |

行情快照现按 exchange.code.asset_type 复合身份存储（例如 SH.600519.stock.csv），允许不同市场存在相同六位代码；旧版六位代码快照可继续读取，并在首次按复合身份更新时迁移历史行情。每次成功更新都会在 versions/ 下保存带 SHA-256 标识的不可变 CSV 快照，读取接口可指定历史版本。若 payload 只有六位代码且证券清单中存在多个同码标的，批量导入会拒绝该文件，避免写错市场；请提供 Code 交易所前缀（如 SH.600519）或可区分的 SetCode。通达信在线自动遍历/分页抓取和后台调度仍待实现，不能把本地批量 payload 导入误认为已经具备在线全市场自动抓取。

可通过 UI 上传多个 payload 文件；也可使用现有单文件脚本：

```bash
python scripts/sync_tdx_data.py --payload 600519_kline.txt --code 600519 --name 贵州茅台
python scripts/sync_tdx_data.py --list
```

`tdx_kline` 的实际网络请求由外部 tdx-connector MCP 执行；QuantLab 负责解析、校验、存储和研究读取。上传文件应保留连接器原始返回内容，便于追溯。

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
