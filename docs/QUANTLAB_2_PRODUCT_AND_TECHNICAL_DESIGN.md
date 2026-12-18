# QuantLab 2.0 产品与技术详细设计

> 文档类型：产品需求（PRD）+ 技术架构设计（TDD）  
> 状态：设计稿，进入实现前评审  
> 版本：2.0-draft  
> 日期：2026-12-18  
> 设计基线：`main` / `7ecf95ef2819ce035fe4b713557b56141babff62`  
> 首期范围：沪深 A 股日频研究，桌面 Web 工作台，单用户本地部署优先  
> 核心目标：从“策略回测演示页”升级为完整、可追溯的量化研究工作流

---

## 0. 执行摘要

QuantLab 当前已经具备行情读取、基础策略、单资产回测、组合回测、Walk-forward、风险指标和真实 A 股数据 CI，但还缺少真正的平台能力：

1. **数据生命周期不完整**：用户无法在产品里初始化数据集、查看数据覆盖范围、执行增量更新、检查质量、回滚或追踪数据版本。
2. **策略没有资产化**：策略配置只存在于当前页面交互中，无法建立策略库、保存版本、复现某一次实验或比较策略版本。
3. **缺少研究实验层**：策略参数搜索和 ML 训练没有统一实验记录，难以回答“哪个数据版本、哪些特征、哪些参数、哪份代码产生了这个结果”。
4. **缺少预测工作流**：模型输出、策略信号、组合约束和人工审核没有明确区分，也没有历史预测记录和预测质量跟踪。
5. **交互组织方式不适合复杂研究**：多个功能挤在单一长页面里，缺少工作流导航、任务状态、上下文和操作反馈。

2.0 的设计不是继续给旧页面添加按钮，而是围绕一条完整的研究链路组织产品：

**数据中心 → 特征与研究 → 策略库 / 模型库 → 实验与验证 → 预测与信号 → 组合与风险 → 复盘和迭代**

本设计建议先完成可靠的数据与资产管理底座，再引入经典机器学习模型，最后构建预测与信号中心。机器学习不以复杂模型或“预测准确率”作为目标，而以时间序列外推能力、交易后收益、风险调整表现、稳定性与可解释性作为评价标准。

---

# 第一部分：产品设计

## 1. 产品定位与目标

### 1.1 产品定位

QuantLab 是面向个人量化研究者和小型研究团队的研究型工作台，覆盖：

- 行情数据获取、初始化、更新、版本和质量管理；
- 技术指标、统计特征和机器学习特征工程；
- 规则策略、参数化策略、机器学习策略及混合策略；
- 可复现的回测、滚动样本外验证和压力测试；
- 预测结果、候选信号、组合构建与风险检查；
- 策略、模型、实验和数据集的持久化管理。

产品优先支持 A 股日频研究，架构上保留未来扩展到分钟数据、ETF、指数和其他市场的空间。

### 1.2 目标用户

| 用户 | 主要任务 | 产品需要提供 |
|---|---|---|
| 个人量化研究者 | 获取行情、研究策略、验证收益 | 数据中心、策略实验室、回测和预测 |
| 策略开发者 | 保存策略、调整参数、对比版本 | 策略库、版本历史、实验记录 |
| ML 研究者 | 构建标签、训练模型、检查泄漏 | 特征与标签配置、时序训练、模型评估 |
| 组合管理者 | 选择信号、控制仓位和风险 | 信号中心、组合构建、风险检查 |

### 1.3 产品目标

首期必须达到以下目标：

- 用户无需手动运行 Python 脚本，就能从 UI 初始化和更新行情数据。
- 用户可以把策略保存为命名、可版本化、可复现的资产。
- 用户可以运行至少两类传统 ML 基线模型，并获得严格的时间序列样本外评估。
- 用户可以生成有明确预测日期、目标期限和数据版本的预测记录。
- 用户可以将预测转换为候选信号，但不能把模型概率直接等同于下单指令。
- 每个回测、训练和预测都能追溯到数据集版本、策略/模型版本和参数快照。

### 1.4 非目标（2.0 首期不做）

- 不连接真实券商账户，不提交真实交易订单。
- 不宣传“AI 自动赚钱”或保证收益。
- 不以深度学习、大语言模型或强化学习作为首期核心算法。
- 不在没有点时数据和完整股票池的情况下声称消除了幸存者偏差。
- 不把 Streamlit 单用户原型直接包装成多租户、多人协同的企业系统。
- 不实现未经验证的分钟级撮合和盘口级市场冲击仿真。

---

## 2. 产品信息架构与导航

### 2.1 顶层导航

改为以任务为中心的一级导航，避免把所有功能放在一张长页面中。

| 一级模块 | 页面 | 用户要完成的任务 |
|---|---|---|
| 工作台 | 总览 Dashboard | 了解数据健康、最近任务、策略表现和待处理问题 |
| 数据中心 | 数据集、数据初始化、数据更新、质量检查、数据版本 | 获取并维护可用行情 |
| 研究实验室 | 特征库、标签配置、实验运行、实验比较 | 构造研究样本并开展实验 |
| 策略中心 | 策略库、策略详情、策略版本、策略模板 | 创建、保存、复用策略 |
| 模型中心 | 模型库、训练任务、模型评估、模型版本 | 训练、评估和保存模型 |
| 回测验证 | 单策略回测、组合回测、Walk-forward、成本压力测试 | 验证策略的可交易性与稳定性 |
| 预测信号 | 批量预测、预测列表、信号审核、历史跟踪 | 生成并跟踪下一交易日研究信号 |
| 组合与风险 | 组合配置、仓位、风险归因、风险限额 | 把策略信号转化为受约束的组合 |
| 系统设置 | 数据源、成本模型、交易日历、存储和备份 | 管理系统环境和研究约定 |

### 2.2 全局 UI 结构

采用桌面优先布局，页面结构统一：

1. **左侧导航栏**：一级模块和二级页面；当前模块高亮，支持折叠。
2. **顶部上下文栏**：当前项目/工作区、数据集、市场、日期范围、数据版本。
3. **主工作区**：表格、图表、配置表单和详情面板。
4. **任务状态区**：显示数据同步、模型训练、回测等后台任务状态。
5. **对象详情抽屉或详情页**：统一展示数据集、策略、模型和实验的元数据、版本与关联记录。

不应要求用户理解 Python 包内部模块才能使用功能。关键操作应有明确的主按钮、进度、成功/失败反馈和下一步入口。

### 2.3 工作台首页

首页不再默认显示某一个策略的回测曲线，而是提供全局状态：

- 数据概览：数据集数量、证券数、最新行情日期、最近同步状态、质量告警数。
- 最近研究：最近实验、最近回测、最近训练任务及其状态。
- 策略概览：收藏策略、最近使用策略、策略版本变化。
- 模型概览：可用模型、最近训练时间、最近 OOS 指标。
- 预测概览：最新预测批次、未审核候选信号、近期预测误差。
- 待处理事项：数据缺口、同步失败、模型过期、预测数据过时等。

所有卡片都应能点击进入相应详情，而不是只显示静态数字。

---

## 3. 关键用户工作流

### 3.1 首次使用：初始化数据

**目标：** 用户首次打开 QuantLab，能够从 UI 建立自己的 A 股历史数据集。

操作流程：

1. 进入「数据中心 → 新建数据集」。
2. 选择市场和数据源：首期为沪深 A 股 / BaoStock；同时支持 CSV 导入。
3. 选择证券范围：
   - 手动输入代码列表；
   - 从内置示例股票池选择；
   - 未来扩展为指数成分、行业或自定义股票池。
4. 选择数据频率（日线）、起始日期、结束日期和复权口径。
5. 系统预估请求范围、证券数和数据量，并展示风险提示。
6. 用户点击「开始初始化」。
7. 系统创建任务，逐证券获取行情、标准化、校验并落盘。
8. 任务完成后展示成功、部分成功、失败的证券列表，以及每只证券的首尾日期、行数和数据质量。
9. 用户确认后将此次数据快照登记为一个不可变数据集版本。
10. 数据集详情页显示可用状态、最新日期、数据源、复权口径和 SHA-256 manifest。

失败处理：
- 单只证券失败不应丢失其他证券的成功结果。
- 允许重试失败证券。
- 未达到质量门槛的数据不得标记为「可用于研究」。
- 不覆盖旧快照；失败任务可继续写入独立的 staging 区域。

### 3.2 日常使用：更新数据

**目标：** 用户能看见数据是否过期，并通过 UI 更新。

操作流程：

1. 数据集详情显示「最新行情日期」「最近同步时间」「更新状态」。
2. 用户点击「检查更新」，系统先比较交易日历与数据最新日期。
3. 用户选择「增量更新」或「重建复权快照」。
4. 增量更新对不复权/可安全追加的数据，从末尾日期向前回溯重叠窗口，再执行去重和校验。
5. 对供应商直接返回的前复权历史，不能假设历史价格永远不变：默认重拉完整配置区间，或按明确的快照策略进行全量重建。
6. 更新完成后生成新数据集版本，旧版本保留。
7. 页面显示新增行数、修订行数、缺失日期、异常记录和新旧版本差异。
8. 用户可设定自动更新频率；系统仍需提供手动更新入口。

更新原则：
- 更新必须幂等：同一数据源、证券、日期、口径重复运行不会产生重复记录。
- 重叠窗口内的供应商修订要被识别，不简单地“只 append”。
- 任何更新都不能静默修改已被实验引用的历史快照。
- 更新失败时保留上一个可用版本，不让数据集状态倒退为不可用。

### 3.3 创建与保存策略

**目标：** 每个策略都成为可复用、可比较、可追溯的产品对象。

操作流程：

1. 进入「策略中心 → 新建策略」。
2. 选择策略类型：规则策略 / 参数化策略 / ML 模型策略 / 混合策略。
3. 选择模板，例如买入持有、双均线、RSI、动量或 ML 排名策略。
4. 配置参数、交易方向、持仓规则和再平衡频率。
5. 选择默认数据集与基准（也允许执行时再选择）。
6. 点击「保存草稿」，获得唯一策略 ID 和版本号。
7. 点击「运行实验」或「运行回测」。
8. 研究结果可关联到该策略版本；修改参数后生成新版本，而不是覆盖历史版本。
9. 策略详情页显示版本树、参数差异、运行记录、最近绩效和备注。

策略状态：
- Draft：草稿，可编辑。
- Active：当前采用版本，可用于预测任务。
- Archived：归档，只读，可复现历史结果。
- Deprecated：不建议继续使用，但保留历史记录。

首期不允许通过 UI 任意执行未审查的 Python 源码。策略配置采用受控的 JSON 配置和已注册策略类型，降低代码执行风险。

### 3.4 机器学习实验与模型训练

**目标：** 用户不需要手工拼接 Notebook，也能完成有纪律的 ML 研究。

操作流程：

1. 进入「研究实验室 → 新建 ML 实验」。
2. 选择数据集快照和证券范围。
3. 选择目标任务：
   - 未来 N 日收益率回归；
   - 未来 N 日上涨概率分类；
   - 横截面收益排序（后续扩展）。
4. 选择预测期限，例如 5 / 10 / 20 个交易日。
5. 选择特征组，例如价格动量、趋势、波动率、成交量和相对强弱。
6. 选择算法：基线 Logistic Regression、Ridge/ElasticNet、HistGradientBoosting 等。
7. 设定训练窗口、验证窗口、测试窗口、purge/embargo 长度和滚动方式。
8. 系统先做样本数量、标签覆盖率、缺失值、时间区间和潜在泄漏检查。
9. 用户运行训练，查看训练进度、日志和结果。
10. 训练完成后比较基准模型、传统模型、复杂模型的 OOS 表现。
11. 用户将模型保存为新模型版本；模型版本绑定特征清单、标签定义、数据快照和训练参数。

### 3.5 生成预测与候选信号

**目标：** 把模型预测转换为有上下文、有审核、有记录的研究信号。

操作流程：

1. 进入「预测信号 → 新建预测批次」。
2. 选择已保存模型/策略版本、数据集版本、股票范围和 as-of 日期。
3. 系统检查数据是否覆盖 as-of 日期，特征是否齐备，模型版本是否匹配。
4. 批量运行推理并生成预测记录。
5. 展示证券、预测期限、预测收益/上涨概率、模型评分、数据日期和模型版本。
6. 可选的信号转换策略将模型评分转成候选买入/观察/回避信号。
7. 候选信号经过现金、仓位上限、流动性、停牌、涨跌停和风险限额检查。
8. 用户在「信号审核」中确认、忽略或加入观察列表。
9. 所有预测和审核动作均保留时间戳、模型版本和原因。
10. 后续新行情进入后，系统跟踪预测误差、方向命中率、收益分层和校准情况。

必须区分：
- **Prediction（预测）**：模型对目标变量的估计。
- **Signal（信号）**：经过策略规则映射后的研究建议。
- **Portfolio Target（组合目标）**：应用风险限额后的目标权重。
- **Order（订单）**：2.0 不实现，不连接券商。

预测输出不是收益保证，也不是个性化投资建议。

---

# 第二部分：技术架构设计

## 4. 总体架构

采用分层、模块化的单体架构起步；不因首期需求引入复杂微服务。

```
┌────────────────────────────────────────────────────────────┐
│                    Streamlit Web Workbench                  │
│ Dashboard | Data Center | Research | Strategy | Model       │
│ Backtest | Prediction & Signals | Portfolio & Risk          │
└────────────────────────────┬───────────────────────────────┘
                             │ Application Services
┌────────────────────────────▼───────────────────────────────┐
│                    Application Layer                       │
│ DatasetService | IngestService | StrategyService            │
│ ExperimentService | ModelService | PredictionService        │
│ BacktestService | PortfolioService | JobService              │
└─────────────┬───────────────────────┬───────────────────────┘
              │                       │
┌─────────────▼────────────┐ ┌────────▼───────────────────────┐
│ Domain / Research Engine │ │ Provider / Storage Adapters   │
│ Features & Labels        │ │ BaoStock | Yahoo | CSV         │
│ Strategy Registry        │ │ Metadata DB | Parquet Store    │
│ ML Pipeline              │ │ Model Artifact Store           │
│ Backtest & Validation    │ │ Cache | Manifest | Calendar    │
│ Portfolio & Risk         │ │ Job Runner                     │
└─────────────┬────────────┘ └────────┬───────────────────────┘
              │                       │
┌─────────────▼───────────────────────▼───────────────────────┐
│              Persistent Workspace / Artifacts              │
│ SQLite (metadata) | Parquet (market/features) | Joblib      │
│ JSON manifests | CSV/JSON exports | Logs                    │
└────────────────────────────────────────────────────────────┘
```

### 4.1 技术选型

| 层 | 首期建议 | 选择原因 |
|---|---|---|
| UI | Streamlit 多页面 / 页面路由 | 沿用现有代码，减少重写成本，先解决工作流 |
| 语言 | Python 3.11+ | 与现有引擎兼容 |
| 数据处理 | pandas / NumPy | 延续现有 OHLCV、回测接口 |
| 行情接入 | BaoStock Adapter、Yahoo Adapter、CSV Adapter | provider 解耦 |
| 元数据存储 | SQLite | 本地单用户部署简单、无需额外服务 |
| 行情与特征存储 | Parquet + 分区目录 | 适合批量时序读写和快照 |
| 分析查询 | pandas，必要时引入 DuckDB | 先控制复杂度，再扩展大样本分析 |
| ML | scikit-learn Pipeline | 预处理与模型绑定，避免数据泄漏 |
| 模型工件 | joblib + JSON metadata + SHA-256 | 可复现、可追踪 |
| 任务 | 首期任务表 + 可恢复任务执行器 | 数据初始化和训练可展示状态 |
| 测试 | pytest + Ruff + CI | 既有工程体系可复用 |

ML 相关依赖应作为 optional extra，例如 `pip install -e ".[ml,dev,cn-data]"`，避免不使用 ML 的轻量部署也安装全部依赖。版本范围和锁定策略在实现阶段确定。

### 4.2 项目目录目标形态

```
app.py
pages/
  01_dashboard.py
  02_data_center.py
  03_research_lab.py
  04_strategy_center.py
  05_model_center.py
  06_backtest_validation.py
  07_prediction_signals.py
  08_portfolio_risk.py
src/quantlab/
  data/
    providers/
    ingest.py
    quality.py
    repository.py
    manifest.py
  features/
    technical.py
    cross_sectional.py
    builder.py
  labels/
    returns.py
  strategies/
    registry.py
    definitions.py
    signals.py
  ml/
    dataset.py
    pipeline.py
    evaluation.py
    registry.py
    inference.py
  backtest/
    engine.py
    portfolio.py
    walkforward.py
    costs.py
  services/
    dataset_service.py
    ingest_service.py
    strategy_service.py
    experiment_service.py
    model_service.py
    prediction_service.py
  storage/
    database.py
    models.py
    parquet_store.py
    artifacts.py
  jobs/
    runner.py
    repository.py
scripts/
tests/
docs/
workspace/                 # 本地持久化目录，不提交 Git
  quantlab.db
  data/
    raw/
    normalized/
    features/
  artifacts/
    models/
    experiments/
  logs/
  exports/
```

这是目标结构，不要求一次性重写所有模块。应通过兼容层逐步迁移现有 `quantlab.data`、`engine.py`、`portfolio.py` 和 `walkforward.py`。

---

## 5. 数据中心详细设计

### 5.1 数据集对象

数据集不是一个临时 DataFrame，而是带有明确元数据和版本的持久化对象。

核心属性：
- dataset_id：UUID。
- name / description。
- market：CN_A_SHARE 等。
- provider：BaoStock / Yahoo / CSV。
- frequency：首期 1d。
- adjustment：qfq / raw / provider_adjusted / none。
- symbols：证券范围。
- requested_start / requested_end。
- actual_start / actual_end。
- latest_bar_date。
- created_at / updated_at。
- current_version_id。
- status：initializing / ready / partial / stale / failed。
- quality_summary。
- manifest_uri。

### 5.2 存储布局

建议以证券和数据口径为逻辑分区，避免把不同供应商或复权口径混在同一文件。

```
workspace/
  quantlab.db
  data/
    raw/
      provider=baostock/
        market=CN/
          symbol=sh.600519/
            adjustment=qfq/
              snapshot=2026-12-18T070000Z/
                bars.parquet
                metadata.json
    normalized/
      market=CN/
        frequency=1d/
          adjustment=qfq/
            symbol=sh.600519/
              year=2026/
                part-000.parquet
    features/
      dataset_id=<id>/
        feature_set=<id>/
          as_of_year=2026/
            part-000.parquet
  artifacts/
    models/
      <model_id>/
        v0001/
          model.joblib
          metadata.json
          metrics.json
    experiments/
      <experiment_id>/
        config.json
        metrics.json
        predictions.parquet
        logs.txt
  logs/
  exports/
```

Raw 层保留供应商原始返回，normalized 层存储标准化结果。两者通过 manifest 关联。对关键实验使用不可变快照，禁止后台更新覆盖实验引用的历史版本。

### 5.3 数据源接口

所有 Provider Adapter 统一实现以下接口：

```python
class MarketDataProvider(Protocol):
    def provider_name(self) -> str: ...
    def list_instruments(self, market: str) -> DataFrame: ...
    def fetch_bars(
        self,
        symbol: str,
        start: date,
        end: date,
        frequency: str,
        adjustment: str,
    ) -> DataFrame: ...
```

接口还需暴露能力元数据：
- 支持市场与证券类型；
- 支持的频率与复权口径；
- 日期区间语义（end inclusive / exclusive）；
- 成交量、成交额单位；
- 是否提供停牌、交易状态、ST、复权因子等字段；
- 限频与并发约束。

BaoStock 接入需明确区分供应商前复权、不复权和交易状态字段。不得假定某一个 Adapter 的能力对所有数据源都成立。

### 5.4 初始化、更新与版本策略

建议实现三类操作：

**初始化**
- 拉取完整设定区间；
- 对每个 symbol 独立处理；
- 校验并写入 staging；
- 全部完成后生成 dataset version；
- 支持部分成功和失败重试。

**增量更新**
- 从上一个数据日期前的重叠窗口开始拉取，例如 30 个交易日；
- 对 symbol + trade_date 唯一键进行 upsert；
- 比较旧值与新值，记录修订行；
- 生成新版本，不覆盖旧版本；
- 失败回滚到 staging，不污染当前版本。

**复权快照重建**
- 对供应商直接返回的前复权价格，默认完整重拉配置区间或执行明确的全量刷新；
- 新旧快照做差异比较；
- 若历史价格发生变化，记录影响的日期范围和比例；
- 只有校验通过后才切换 dataset 的 current_version_id。

**注意：**供应商前复权序列可能因公司行动发生历史回溯变化，不能对 qfq 数据简单地只追加最新几天。数据版本是研究可复现性的基础。

### 5.5 数据质量规则

分为阻断级错误、警告和统计指标。

| 规则 | 类型 | 处理 |
|---|---|---|
| 日期无法解析、重复键 | 阻断 / 清洗后记录 | 去重并报告，必要时拒绝 |
| OHLC 非正值或 High/Low 关系错误 | 阻断 | 不进入可用版本 |
| 非有限价格或成交量 | 阻断 | 隔离异常行 |
| 行情日期逆序 | 自动标准化 | 排序并记录 |
| 缺少交易日记录 | 警告 | 与交易日历对照，不自动补造价格 |
| 成交量为负或成交额为负 | 阻断 | 隔离异常行 |
| 连续停牌/无成交 | 警告 | 展示，不生成虚拟成交 |
| 复权/不复权价格异常跳变 | 警告 | 交叉检查公司行动和供应商口径 |
| 最新数据落后于最近交易日 | 状态告警 | 标记 stale，提示更新 |

现有标准化函数对缺失 OHLC 有兼容补齐行为。新数据中心必须区分「宽松导入」与「严格真实行情」两种校验配置；真实行情不得因为缺少字段就自动制造 OHLC 记录。

### 5.6 数据中心 UI 页面

页面布局：

- 顶部：数据集数量、证券数、最新行情日期、同步失败数。
- 中部：数据集表格（名称、市场、供应商、频率、口径、证券数、区间、最新日期、质量状态）。
- 右侧/详情：数据覆盖图、证券列表、版本列表和质量报告。
- 操作：新建、初始化、检查更新、增量更新、重建复权快照、导入 CSV、导出、归档。
- 任务区：任务进度、已完成证券数、失败原因、重试按钮。

---

## 6. 持久化元数据模型

首期使用 SQLite，表结构按以下概念设计。所有表需要 created_at、updated_at；涉及不可变研究对象时，还应保存 created_by/source 和内容摘要。

### 6.1 核心表

**instruments**
- instrument_id (PK)
- symbol、exchange、name、market、asset_type
- list_date、delist_date
- board、currency、lot_size、tick_size
- is_active、metadata_json

**datasets**
- dataset_id (PK)
- name、market、provider、frequency、adjustment
- requested_start、requested_end、current_version_id
- status、description

**dataset_versions**
- version_id (PK)
- dataset_id (FK)、version_number
- actual_start、actual_end、bar_count、symbol_count
- manifest_path、sha256、quality_status
- created_at、source_snapshot_at

**dataset_symbols**
- dataset_id、version_id、instrument_id
- first_date、last_date、row_count、status、error_message

**ingest_jobs**
- job_id、dataset_id、operation
- requested_config_json、status、progress
- started_at、finished_at、log_path
- inserted_rows、updated_rows、rejected_rows、error_summary

**strategies**
- strategy_id (PK)
- name、description、strategy_type、owner
- current_version_id、status、tags_json

**strategy_versions**
- strategy_version_id (PK)
- strategy_id (FK)、version_number
- definition_json、code_ref（可空）
- parameter_schema_json、risk_policy_json
- content_hash、created_at、change_note

**experiments**
- experiment_id (PK)
- name、task_type、dataset_version_id
- strategy_version_id / model_version_id（可空）
- config_json、status、started_at、finished_at
- metrics_json、artifact_path、code_revision

**models**
- model_id (PK)
- name、task_type、algorithm、status
- current_version_id、description

**model_versions**
- model_version_id (PK)
- model_id (FK)、version_number
- artifact_path、artifact_sha256
- feature_set_json、label_config_json
- training_config_json、dataset_version_id
- metrics_json、created_at、library_versions_json

**prediction_batches**
- batch_id (PK)
- model_version_id、dataset_version_id
- as_of_date、universe_id、horizon、status
- created_at、row_count、artifact_path

**predictions**
- prediction_id (PK)
- batch_id (FK)、instrument_id、as_of_date
- target_date、predicted_return（可空）
- probability_up（可空）、score
- realized_return（未来填充）、evaluation_status

**signal_batches**
- signal_batch_id (PK)
- batch_id、strategy_version_id
- policy_json、status、created_at

**signals**
- signal_id (PK)
- signal_batch_id、instrument_id
- signal_type、score、target_weight（可空）
- risk_check_status、review_status、review_note

### 6.2 数据库约束

- 同一 dataset version 下，instrument + trade_date 必须唯一。
- 同一 strategy/model 下，version_number 唯一且递增。
- experiment 必须引用精确的数据集版本，不能只引用“当前数据集”。
- prediction batch 必须引用具体 model version 和 dataset version。
- 历史实验、模型和预测不得因新数据更新而重写。
- 文件工件通过相对 workspace 路径或 artifact URI 引用；数据库不存储大型 Parquet 二进制内容。

---

## 7. 策略中心设计

### 7.1 策略类型

统一策略接口，至少支持：

1. RuleBasedStrategy：双均线、RSI、动量等规则。
2. ParameterizedStrategy：可网格搜索、Walk-forward 的参数策略。
3. MLScoringStrategy：读取已保存模型的预测分数。
4. HybridStrategy：规则信号与 ML 分数经过明确权重/门槛组合。

### 7.2 策略定义

建议配置形态：

```json
{
  "schema_version": 1,
  "strategy_type": "rule_based",
  "name": "MA Trend 20/60",
  "universe": {"dataset_id": "dataset-uuid"},
  "signal": {
    "method": "ma_cross",
    "parameters": {"fast": 20, "slow": 60}
  },
  "position": {
    "mode": "long_flat",
    "max_exposure": 1.0
  },
  "execution": {
    "decision_time": "after_close",
    "execution": "next_open"
  },
  "risk_policy": {
    "max_positions": 10,
    "max_single_weight": 0.1
  }
}
```

所有策略定义必须 schema 校验；未知字段、非法参数和不支持的策略类型要明确报错。自定义 Python 插件执行能力留到后续经过沙箱和权限设计后再做。

### 7.3 策略版本规则

- 每次保存已发布策略都产生新版本。
- Draft 可以编辑；实验和回测引用的策略版本不可变。
- 可 compare versions：参数差异、规则差异、代码 revision、研究指标和备注。
- 支持复制策略为新策略，不直接覆盖其他策略。
- 删除策略应优先归档；被实验引用的版本不能硬删除。

---

## 8. 研究实验与特征工程

### 8.1 特征分层

**技术特征**
- 1/5/10/20/60 日收益率；
- 均线距离、均线斜率、趋势强度；
- RSI、ATR、滚动波动率；
- 过去 N 日最大回撤、振幅；
- 成交量变化、成交额分位数、换手率（供应商可用时）。

**相对特征**
- 相对沪深 300 收益；
- 行业相对收益（需要可靠行业分类数据时）；
- 横截面收益排名和波动率排名。

**市场状态特征**
- 指数趋势、市场波动状态；
- 上涨家数比例、全市场成交额等（需要扩展全市场数据）。

所有特征必须声明：
- 计算窗口；
- 所需原始字段；
- 最早可用日期；
- 是否依赖当日收盘后才能得到；
- 适用频率；
- 缺失处理方式；
- 版本与公式摘要。

### 8.2 标签与预测目标

首期提供两类监督学习目标：

- 回归：未来 N 个交易日收益。
- 分类：未来 N 个交易日收益是否大于 0，或是否超过用户设定门槛。

若模型在交易日 t 收盘后做预测、策略在 t+1 开盘执行，则标签应与这个执行假设一致。例如 N 日持有期可定义为：

`label_t = Open_(t+N+1) / Open_(t+1) - 1`

其中 `Open_(t+1)` 是预测信号之后第一个可执行开盘价，`Open_(t+N+1)` 是持有 N 个 open-to-open 区间后的退出价格。标签最后 N+1 个观察值自然缺失，不得填零。

若研究目标另有设定（例如 close-to-close 或相对指数收益），必须在 label_config 中完整记录，不能混用。

### 8.3 特征存储

- 按 dataset version + feature_set version 生成特征快照。
- 分区存储日期和证券代码。
- 每个 feature set 包含公式版本、参数、缺失值规则和代码 revision。
- 对同一输入和同一 feature version，输出应可重复。
- 训练时严格校验特征数据与标签索引是否对齐。

---

## 9. 机器学习设计

### 9.1 ML 的使用原则

ML 的作用是提取规则难以表达的非线性关系、预测条件分布或对股票横截面排序；不是代替研究设计和交易约束。

首期推荐从经典监督学习开始：
- Logistic Regression：上涨概率基线。
- Ridge / ElasticNet：收益率回归基线。
- HistGradientBoosting：捕捉非线性与特征交互。
- Random Forest 可作为补充比较，不默认作为最优模型。

不建议首期直接引入 Transformer、LSTM、强化学习或复杂集成。样本量、标签噪声和市场状态漂移会让复杂模型更容易过拟合，也增加调试成本。

### 9.2 防止未来信息泄漏

必须将以下规则作为 ML 引擎的硬约束：

1. 所有特征在 as-of date 当时必须可得。
2. 标签只能引用预测时点之后的价格。
3. 标准化、缺失值填充、特征筛选和校准器必须在训练折内 fit。
4. 禁止随机打乱时间序列做 train_test_split。
5. 训练、验证和测试必须按时间顺序切分。
6. 对 N 日前瞻标签，训练与验证边界至少 purge 掉标签重叠区间；再设置 embargo 缓冲期。
7. 多证券面板按日期整体切分，不能让同一交易日的横截面股票随机泄漏到训练和测试。
8. 超参数搜索只能使用训练/验证区间，最终测试集只评估一次。
9. 每折输出训练期、验证期、测试期的精确日期。
10. 必须有未来数据扰动测试：改变测试区间之后的价格，不得改变此前特征、历史预测和已选择的训练参数。

### 9.3 样本切分建议

首期支持两种模式：

**固定时间切分**
- Train：早期历史；
- Validation：训练期之后；
- Test：最后一段完全留出的时间区间；
- 每个区间之间按标签期限 purge/embargo。

**滚动 Walk-forward**
- 使用过去固定长度训练窗口；
- 可选独立验证窗口做参数选择与概率校准；
- 测试窗口紧随其后，互不重叠；
- 每次向前滚动，重训并重新推断；
- 最终拼接 OOS 预测，统一计算模型与策略指标。

默认建议先用固定时间切分做开发调试，再用滚动 Walk-forward 作为正式研究结果。

### 9.4 模型评估

分类模型：
- ROC-AUC、PR-AUC；
- Accuracy、Precision、Recall；
- Brier Score、Calibration Curve；
- 分数分桶后各桶未来收益。

回归模型：
- MAE、RMSE；
- Rank IC / Spearman IC；
- 预测收益分层；
- 多空分组收益（研究分析，不默认实盘）。

交易层面：
- 扣成本后累计收益与 CAGR；
- Sharpe、Sortino、最大回撤；
- 换手率、持仓数量、行业/个股集中度；
- 与买入持有、指数和简单因子基准对比；
- 各年份、市场状态、滚动窗口表现。

不能只显示训练准确率。首页默认突出 OOS 指标和与基准的差异。

### 9.5 模型保存与复现

模型版本必须保存：
- 算法和超参数；
- 特征集名称、版本和列顺序；
- 标签定义和预测期限；
- 数据集 ID 与 version ID；
- 训练/验证/测试日期；
- 预处理 Pipeline；
- 随机种子（若适用）；
- Python / pandas / NumPy / scikit-learn 版本；
- 评估指标；
- artifact SHA-256；
- 训练代码 revision。

模型工件默认存储在本地 workspace。只加载由 QuantLab 可信训练流程生成的工件，不允许直接加载用户上传的任意 joblib 文件。

### 9.6 模型生命周期

- Draft：训练完成待评估；
- Validated：满足预设 OOS 和质量门槛；
- Active：被选为当前预测模型；
- Retired：停止生成新预测，但保留历史；
- Failed：训练失败或工件校验失败。

激活模型不代表模型有持续预测能力。需要监控数据漂移、特征分布漂移和预测质量衰减。

---

## 10. 预测与信号中心设计

### 10.1 批量预测

一次预测批次必须包含：
- model_version_id；
- dataset_version_id；
- as_of_date；
- universe；
- feature_set_version；
- prediction_horizon；
- run timestamp；
- 成功/失败样本数；
- 推理日志与配置快照。

每条预测至少输出：
- 股票代码和名称；
- 预测日期；
- 目标期限和目标日期；
- 预测收益或上涨概率；
- 原始 score；
- 特征完整性状态；
- 模型版本；
- 数据集版本。

### 10.2 信号策略

把预测转换为信号必须单独配置，例如：

- 概率/预测收益阈值；
- 横截面 Top-K 或 Top percentile；
- 最低成交额/流动性门槛；
- 单只股票最大权重；
- 最大持仓数量；
- 单行业权重上限（有行业数据时）；
- 现金保留比例；
- 换手约束；
- 风险过滤（波动率、回撤或停牌/涨跌停状态）。

这些策略是显式且可版本化的，不得隐藏在 UI 里的临时 if/else。

### 10.3 信号审核状态

信号状态：
- New：新生成；
- Reviewed：已查看；
- Accepted：纳入观察/研究组合；
- Rejected：明确忽略；
- Expired：超过有效期；
- Invalidated：数据或模型版本发生问题，需要重新检查。

审核动作必须记录人、时间、备注和原信号快照。

### 10.4 预测质量跟踪

随着新行情进入，后台更新 realized outcome：
- 方向命中率；
- 预测概率校准；
- 预测收益与实际收益的误差；
- 分数分桶收益；
- 分模型版本、预测期限和市场状态的稳定性。

如果某个模型长期劣化，应提醒用户重新训练或停用，而不是继续把旧预测显示为最新建议。

---

## 11. 回测与组合层改造

### 11.1 统一执行模型

策略和 ML 输出都必须进入同一执行/回测层。不能为 ML 另写一个忽略交易成本和成交时点的简化回测。

单资产日频默认约定：
- t 日收盘后产生目标；
- t+1 日开盘执行；
- 使用 open-to-next-open 区间收益；
- 成本在成交时先扣除；
- 最后一段没有完整退出价格的区间不计入。

组合日频默认约定：
- t 日收盘后产生权重指令；
- 下一可用执行时点成交；
- 自然权重漂移；
- 按实际换手计算成本；
- 现金收益率由配置确定。

执行模型必须作为 Strategy/Experiment/Backtest 配置的一部分保存，避免不同结果使用不同约定却无法识别。

### 11.2 A 股交易约束路线

需分阶段补齐：
- T+1 可卖约束；
- ST 与不同板块涨跌幅限制；
- 停牌和无成交；
- 一字涨停/跌停不可成交；
- 交易单位、最小价格变动；
- 印花税、佣金最低收费、过户费；
- 交易日历与节假日；
- 复权价格与真实成交价格的关系。

在真实交易约束完成前，回测界面必须显示“简化执行模型”标签，不能误导为可实盘复现。

### 11.3 对比分析

每次实验可选择：
- 单资产买入持有；
- 沪深 300、沪深 500 等基准（有数据时）；
- 等权组合；
- 简单动量/均值回归基准。

比较统一日期范围、复权口径和成本假设。基准不可因数据缺失静默改变区间。

---

## 12. 任务与状态管理

初始化行情、更新、训练、全市场预测、批量回测都可能较耗时，需要统一任务模型。

### 12.1 Job 状态

- queued：等待执行；
- running：执行中；
- succeeded：成功；
- partial：部分成功；
- failed：失败；
- cancelled：取消。

Job 字段：
- job_id、job_type、owner；
- config_json；
- progress_current / progress_total；
- started_at / updated_at / finished_at；
- status、error_code、error_message；
- log_path、result_uri。

### 12.2 任务执行方式

首期单用户模式可用可恢复的本地任务执行器：
- UI 启动任务后写入 Job 记录；
- 执行前保存完整配置；
- 按证券/时间分块执行；
- 分块落盘并更新进度；
- 失败后可按失败对象重试；
- 页面轮询 Job 状态并展示日志摘要。

任务执行不能只依赖当前页面内存变量，因为 Streamlit 重跑会导致状态丢失。长期任务要和浏览器会话解耦。

### 12.3 自动更新

- 手动更新始终可用；
- 定时更新是可选配置；
- 定时更新按交易日历判断，不只按自然日；
- 更新失败显示告警并保留上一个可用数据版本；
- 自动任务不得覆盖正在被实验引用的快照。

---

## 13. 交互与视觉规范

### 13.1 交互原则

- 一页只解决一个主要任务。
- 表格优先呈现可操作对象，图表解释对象状态。
- 所有耗时操作要有进度和可见的任务记录。
- 所有修改要有保存、取消和未保存状态。
- 删除、覆盖、重建快照等不可逆或高影响操作需要确认。
- 默认值要合理，但重要研究假设不能藏在默认值里。
- 错误消息说明哪个对象、哪个阶段、如何修复。
- 同一对象在各页面共享 ID、名称和版本信息。

### 13.2 统一状态标签

数据集：未初始化 / 初始化中 / 可用 / 部分可用 / 已过期 / 失败。  
策略：草稿 / 生效 / 已归档 / 已弃用。  
实验：排队 / 运行中 / 成功 / 部分成功 / 失败。  
模型：草稿 / 已验证 / 生效 / 已退役 / 失败。  
预测批次：排队 / 推理中 / 成功 / 部分成功 / 失败。  
信号：新建 / 已审核 / 接受 / 拒绝 / 过期 / 失效。

状态颜色必须有固定语义，同时保留文字标签，不能只靠颜色识别。

### 13.3 重要空状态

- 没有数据集：展示「新建数据集」入口和 CSV 示例。
- 没有策略：展示策略模板和「从模板创建」。
- 没有模型：展示 ML 训练向导和基线模型说明。
- 没有预测：展示生成预测批次入口。
- 没有实验：展示从数据集启动实验的流程。

空页面不能只显示空白表格或异常堆栈。

---

# 第三部分：质量、风险和交付计划

## 14. 安全、备份与可靠性

### 14.1 路径与输入安全

- 所有上传文件名和 symbol 输入都要规范化。
- 文件写入路径必须限制在 workspace 根目录内。
- CSV 大小、行数和列数应有合理限制。
- 任务配置需要 schema 校验。
- UI 不执行任意 SQL 或 Python。
- 模型工件只接受可信训练过程生成的文件。

### 14.2 备份恢复

首期至少提供：
- SQLite 数据库备份；
- dataset manifest 与 Parquet 目录备份；
- model/experiment artifact 备份；
- workspace 整体导出说明；
- 恢复后执行完整性校验。

### 14.3 可观测性

所有任务记录：
- 任务配置；
- 起止时间与耗时；
- 输入对象 ID / 版本；
- 成功和失败数量；
- 异常堆栈摘要；
- 输出路径与 hash。

日志不可只存在控制台。用户应能在任务详情中查看主要日志和失败对象。

---

## 15. 测试与验收标准

每一个阶段完成后必须满足对应验收，而不是以“页面能打开”为交付标准。

### 15.1 数据中心验收

- 可从 UI 创建数据集并启动初始化。
- 可显示证券级成功/失败状态和真实覆盖区间。
- 可手动检查更新并执行增量更新。
- 重复更新不产生重复行情记录。
- qfq 重建能够生成新版本并保留旧版本。
- 每个版本具备 manifest、质量报告和 SHA-256。
- 失败更新不会破坏当前可用版本。
- 缺失数据不会在真实行情模式下被静默补造。

### 15.2 策略库验收

- 能创建、保存、复制、归档策略。
- 编辑策略会生成新版本。
- 历史回测能精确引用策略版本。
- 页面刷新或服务重启后策略仍存在。
- 不能删除仍被实验引用的策略版本。

### 15.3 ML 验收

- 至少实现 Logistic Regression 分类和 Ridge/ElasticNet 回归中的基线，以及一种树模型。
- 所有预处理器只在训练折 fit。
- 禁止随机时间切分。
- 有 purge/embargo 机制。
- 测试集只用于最终评估。
- 未来数据扰动测试通过。
- 每次训练可保存模型和完整 metadata。
- OOS 报告提供分类/回归指标与成本后交易指标。
- 与简单基准模型比较，不以训练指标作为默认展示。

### 15.4 预测/信号验收

- 能选择模型版本、数据版本、预测日期和证券范围生成批次。
- 同一个 batch 可追溯完整配置。
- 预测与信号分离保存。
- 信号可以审核、拒绝、过期和导出。
- 后续行情进入后能回填实际结果。
- 若输入数据日期落后或模型/特征版本不兼容，则阻止生成并解释原因。

### 15.5 工程验收

- Python 3.11 / 3.12 质量检查通过。
- 所有新服务模块有单元测试。
- 数据 Provider 使用 mock 测试；真实数据 CI 独立运行。
- 文件库和数据库可在重启后恢复。
- 不允许任务失败后出现“UI 显示成功”的假状态。

---

## 16. 分阶段实施路线

以可验证价值为优先，建议分五个阶段交付。

### Phase 0：设计与底座（本文件）

产出：
- PRD/TDD；
- 数据 schema；
- 目标导航和用户流程；
- 执行/ML 约束与验收标准。

完成标准：设计评审通过后再大规模改代码。

### Phase 1：数据中心 + 持久化（最高优先级）

交付：
- SQLite 元数据层；
- Parquet 行情仓库；
- BaoStock/CSV Provider Adapter；
- UI 新建、初始化、更新、质量检查、版本查看；
- 任务状态和错误日志；
- 数据清单导出与备份。

完成后，用户不再需要记住或手工运行脚本来初始化/更新行情。

### Phase 2：策略中心 + 实验追踪

交付：
- 策略模板；
- 策略 JSON 定义和 schema 校验；
- 策略保存、复制、归档、版本比较；
- 实验记录、数据/策略版本关联；
- 回测结果保存与历史比较。

完成后，用户可以从保存策略启动多个可追溯实验。

### Phase 3：特征与 ML 实验室

交付：
- 特征集定义；
- 标签构建器；
- Logistic / Ridge / HistGradientBoosting 基线；
- 时间序列切分、purge/embargo、walk-forward；
- 模型指标、分层收益和校准评估；
- 模型库和模型版本。

完成后，机器学习进入正式研究流程，而不是孤立 Notebook 示例。

### Phase 4：预测中心 + 信号审核

交付：
- 批量推理任务；
- 预测批次与预测记录；
- 信号规则/策略转换；
- 风险过滤与人工审核；
- 预测结果跟踪与导出。

完成后，模型可生成可追溯的研究信号，但仍不连接真实交易。

### Phase 5：A 股真实交易约束与组合研究

交付：
- T+1、涨跌停、停牌与费用模型；
- 点时股票池和历史成分；
- 组合优化、行业约束、风险预算；
- Bootstrap、参数稳定性、市场状态分析；
- 数据漂移与模型衰减监控。

完成后再评估纸面交易和券商模拟环境，不自动进入实盘。

---

## 17. 2.0 首期交付边界

为避免再次做成“功能很多但流程不通”，首个可用版本（MVP）只要求以下闭环：

1. **数据**：能从 UI 创建 A 股数据集，初始化并手动增量更新，检查质量并保存版本。
2. **策略**：能创建、保存和版本化至少 4 种规则策略。
3. **回测**：能从策略库选择策略和数据版本运行回测，结果保存到实验记录。
4. **ML**：能针对同一数据集构建基础特征与未来 N 日标签，训练 Logistic Regression 和 HistGradientBoosting 基线，严格按时间切分。
5. **预测**：能对最新可用交易日批量生成模型预测，并转换为候选信号。
6. **追踪**：每条结果都能回溯到数据版本、策略/模型版本和参数。
7. **UI**：顶层导航明确；数据任务、训练任务和预测任务状态可见；空状态与错误状态友好。

如果资源有限，先保证数据、策略和回测的持久化闭环，再逐步开放 ML 和预测入口；不应为了“有 AI”而省略数据版本和防泄漏验证。

---

## 18. 建议默认配置与待确认事项

为保证项目可以先推进，设计采用以下默认值：

| 决策 | 建议默认 |
|---|---|
| 目标市场 | 沪深 A 股 |
| 首期频率 | 日线 |
| UI | 当前 Streamlit，重构为多页面工作台 |
| 部署 | 单用户本地/个人服务器 |
| 元数据存储 | SQLite |
| 行情与特征 | Parquet |
| 初始数据源 | BaoStock + CSV |
| 数据复权 | 同一数据集固定一种口径；raw 与 qfq 分开存储 |
| ML 方向 | 监督学习分类/回归 + 横截面排序后续扩展 |
| ML 基线 | Logistic Regression、Ridge/ElasticNet、HistGradientBoosting |
| 验证 | 时间切分 + purge/embargo + rolling Walk-forward |
| 预测对象 | 未来 5/10/20 日收益/方向，预测和交易信号分离 |
| 实盘交易 | 不启用，不连接真实券商 |

这些是可执行的默认假设，不阻止后续调整。需要产品负责人最终确认的主要问题只有：
- 是否长期坚持 Streamlit，还是在 2.0 之后迁移到独立前后端；
- 目标使用方式是单人个人研究，还是需要多人、账号和权限；
- 首期股票池是手动自选/固定示例，还是需要立即引入全市场历史证券主数据。

---

## 19. 最终设计原则

QuantLab 2.0 的质量标准不是“功能按钮数量”，而是每一个研究对象都有生命周期、每一个结论都有来源、每一个模型都有样本外验证。

必须持续坚持：

- 数据不是临时下载文件，而是带版本和质量状态的研究资产。
- 策略不是页面参数，而是有定义、有版本、有运行历史的研究对象。
- ML 不是为了宣传 AI，而是必须胜过简单基准且在真实 OOS 检验中有证据。
- 预测不是订单，信号不是承诺，必须经过交易约束与风险检查。
- 回测不能只呈现收益，也要呈现假设、成本、基准、失败窗口和样本外结果。
- 新数据、新参数、新模型都不得静默改写旧实验的研究依据。

**最终目标：QuantLab 要成为一个能管理研究过程、能够复现研究结论、也敢于展示策略失败原因的量化研究平台。**
