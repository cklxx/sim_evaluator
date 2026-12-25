# sim_evaluator

AI Infra 仿真通用评估器的独立 Python 实现。本仓库仅包含与具体业务目标无关的确定性通用评估核心，不依赖 GPU，不依赖 LLM judge，不包含仿真运行时或业务权重。

- 形式化契约与公式：[docs/general-metrics-evaluator.md](docs/general-metrics-evaluator.md)
- AI Agent 评估与自动截图规范：[AGENTS.md](AGENTS.md)

## 能力范围

| 模块 | 覆盖内容 |
| --- | --- |
| 类型与校验 | `AIInfraSimResult`、`ExecutedCodeDiffData`、`EvaluatorSpec`、`CompareCase`、`ComparableFeature`、`MetricValue`、`ValidateEvaluationInputs` |
| 内置指标 | `FeaturewiseGini`、`StructuralDiff`、`ScalarMean`、`ScalarStddev`、`ScalarCV`、同 tag 校验 `Dot` |
| 评估编排 | 整组本征波动、逐参考择优、平局最小索引、$N$ 次统计、全指标同 tag 点积、严格失败传播 |
| 数据适配器 | `callwatch/1` JSON、`nsys-timeline/1` JSON、`.nsys-rep` / `.sqlite`、`metaops` `.jsonl(.gz)`、归一化代码改动比例（`code_diff` + `repomix_line_count`） |
| 易用与可视化 | `from-dir` 目录自动发现、Markdown 汇总表输出、`perfetto` 双轨 `.json.gz` 导出 |

## 四项通用指标

| 指标名 | MetricId | Tag | 语义摘要 |
| --- | --- | --- | --- |
| 调用栈差异 | `callwatch_stack_distance` | `distance` | `FeaturewiseGini` 逐调用栈等权比较出现与次数 |
| 调用顺序差异 | `callwatch_call_order_distance` | `distance` | `StructuralDiff` 联合折叠后比较有序调用模式及次数 |
| 执行事件结构差异 | `nsys_structure_distance` | `distance` | `StructuralDiff` 比较底层执行事件结构特征及次数 |
| 执行代码改动比例 | `executed_code_line_difference` | `distance` | $(A + D) / (L_{gt} + L_{sim})$，新增删除行除以两侧 repomix 源码总行数 |

## 安装

核心包仅依赖 Python 标准库（`>=3.10`）；`StructuralDiff` 依赖 [`lixinqi/rp_expr`](https://github.com/lixinqi/rp_expr)（`2433e655+`）。

```bash
# 仅安装核心包
pip install -e .

# 安装完整依赖（含 lixinqi/rp_expr 与开发测试工具）
pip install -e ".[rp-expr,dev]"
```

## 快速开始

### 1. 目录一键评估（推荐）

将采集得到的 `gt_0..N-1`（Real GPU）与 `sim_0..N-1`（Zero-GPU）文件放入同一目录，无需手写 JSON：

```bash
sim-evaluator from-dir ./eval_bundle \
  --format markdown \
  --title "Zero-GPU vs Real GPU" \
  --save-request ./eval_bundle/request.json \
  --output ./eval_bundle/report.md
```

支持的文件后缀自动识别：
- Callwatch：`*_cw.json`、`*_callwatch.json`、`*.callwatch.json`
- NSYS / CUDA Trace：`*.nsys-rep`、`*.sqlite`、`*_nsys.json`、`*.jsonl`、`*.jsonl.gz`
- 可选代码差异与篇幅：`*.diff`、`*.patch`、`*_repomix.{txt,md,xml}`（或 `--repomix-lines` / `--no-code-diff`）

### 2. 导出 Perfetto 双轨对比 Trace

将 Real GPU 与 Zero-GPU 轨迹对齐导出为单份 `.json.gz`，直接在 [ui.perfetto.dev](https://ui.perfetto.dev) 中对比查看：

```bash
# 全量对比
sim-evaluator perfetto eval_bundle/gt_0.nsys-rep eval_bundle/sim_0.nsys-rep \
  -o eval_bundle/perfetto_full.json.gz

# 稳态局部放大窗口
sim-evaluator perfetto eval_bundle/gt_0.nsys-rep eval_bundle/sim_0.nsys-rep \
  -o eval_bundle/perfetto_zoom.json.gz --zoom-start 1000 --zoom-count 140
```

### 3. 标准请求 JSON 入口

```bash
# 运行内置合成示例（JSON 输出）
sim-evaluator examples/sample_input.json

# 输出为 Markdown 报告
sim-evaluator examples/sample_input.json --format markdown

# 指定 canonical_cuda 模式对比真实 .nsys-rep / SQLite
sim-evaluator request.json --nsys-mode canonical_cuda --nsys-thread cuda_runtime
```

成功时退出码为 `0`；任一校验、提取或必需指标失败时返回非零退出码并明确报错，不输出部分总分。

## NSYS 解析模式

`nsys` 适配器支持 `.json`（`nsys-timeline/1`）、`.jsonl(.gz)`（`METAOPS_CUDA_TRACE_LOG`）、`.sqlite` 与 `.nsys-rep`（自动调用 `nsys export --type=sqlite` 并复用最新同名缓存）：

- **`raw_threads`（默认）**：按 `(pid, tid)` 严格分线程解析，禁止跨线程合并。
- **`canonical_cuda`**：面向 Real GPU（CUPTI）与 Zero-GPU（NVTX / MetaOps）跨端对齐，规范化 CUDA Runtime API 后缀，剥离闭源库内部子调用，输出 `main`、`autograd` 与 `cuda_runtime` 逻辑轨迹。

## 输入约束摘要

- `ground_truth` 与 `simulated` 等长且 $N \ge 2$。
- 全部 $2N$ 次运行的 `callwatch` 与 `nsys` 相对路径均互不相同，且位于 `extra_data_root_dir` 之下。
- `AIInfraExecResult` 的代码差异采用 `OptExecutedCodeDiffMixin`：`code_diff: {"code_diff": str, "repomix_line_count": int}` 或 `no_code_diff: null`（参与 `executed_code_line_difference` 时须提供 `ExecutedCodeDiffData`）。
- `spec.metric_ids` 非空、无重复；`spec.weights` 非负有限且和为 `1.0`；参与 `Dot` 的全部 `MetricValue` 必须同 tag，禁止混合 tag。
- `MetricValue` 的四个 tag 为：`distance`、`similarity`、`bigger_is_better`、`smaller_is_better`（仅 `distance` 与 `similarity` 限定在 `[0, 1]`）。

## 测试与静态检查

```bash
ruff check src tests
mypy src
pytest -v
```

## 边界说明

- **`.nsys-rep` 自动导出**：需系统 `PATH` 中具备 `nsys` CLI（或存在更新的同名 `.sqlite` 缓存）。
- **`rp_expr` 依赖边界**：`LixinqiRpExprAdapter` 严格对齐 `lixinqi/rp_expr@2433e655`，未安装时不静默降级。
- **配套仿真运行时**：Zero-GPU 端到端采集桥接见 [`cklxx/metaops`](https://github.com/cklxx/metaops) 中的 `metaops.sim_eval_bridge`。
