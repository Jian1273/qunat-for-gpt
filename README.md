# QuantLab · 量化研究工作台

一个以研究可信度为优先的 Python 量化平台起点：行情接入、策略信号、带交易成本的历史回测、绩效评估和尾部风险诊断都在一个可复现的工作流中完成。

> 当前版本为研究 / 教育用途，不连接券商、不执行实盘订单，也不构成投资建议。历史回测不代表未来表现。

## 功能

- **行情层**：Yahoo Finance 日线接入、CSV 导入、字段标准化和可重复的模拟数据。
- **策略实验室**：双均线趋势、RSI 均值回归、时间序列动量、买入并持有。
- **回测引擎**：信号下一根 bar 执行，避免同 bar 前视；根据仓位变化扣除手续费和滑点。
- **绩效分析**：累计收益、CAGR、波动率、Sharpe、Sortino、最大回撤、Calmar、盈利日占比和盈利因子。
- **风险分析**：历史 VaR / CVaR、最差单日、滚动波动率、滚动 Sharpe 和回撤。
- **工作台**：净值对比、持仓 / 信号检查、结果 CSV 导出。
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

打开 Streamlit 显示的本地地址。首次启动默认使用内置模拟行情，页面会明确标注模拟数据；切换到 Yahoo Finance 可尝试加载真实历史行情，或上传自己的 CSV。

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

## 回测约定与限制

1. 策略在 t 日收盘后计算信号，仓位从 t+1 日开始生效。
2. 收益使用日线 close-to-close；仓位为 0 到 1 的多头敞口。
3. 每次仓位变化按换手乘以（手续费 bps + 滑点 bps）扣费。
4. 买入持有基准不扣交易成本；当前无风险利率按 0 处理。
5. 不包含盘中撮合、涨跌停 / 停牌、税费、借券、杠杆、资金费率、冲击成本、组合约束和交易所日历差异。
6. 指标基于样本估计；短样本、参数搜索和幸存者偏差会导致过拟合风险。

## 测试与代码质量

```bash
pytest
ruff check src app.py tests
```

## 路线图

- **下一阶段**：多资产组合回测、资产权重 / 再平衡、行业与基准归因。
- **研究质量**：滚动样本外验证、Walk-forward、参数稳定性、交易级别归因和基准对齐。
- **数据治理**：缓存 / 复权校验、交易日历、数据版本、供应商适配器和质量报告。
- **实盘前置**：纸面交易、订单状态机、限额 / 熔断、审计日志、密钥管理和人工审批；通过独立验收前不启用真实资金交易。

欢迎在 Issues 中提交需求和数据源适配建议。
