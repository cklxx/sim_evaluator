# sim_evaluator

AI Infra 仿真通用评估器的独立 Python 实现。评估器按物理线程 `(pid, tid)` 组织每次运行特征，通过双星型线程匹配对齐多次运行后计算距离，不依赖 GPU、LLM judge 或业务权重。

- 形式化契约与公式：[docs/general-metrics-evaluator.md](docs/general-metrics-evaluator.md)
- 完整端到端案例解析：[docs/complete-case.md](docs/complete-case.md)
- AI Agent 评估与自动截图规范：[AGENTS.md](AGENTS.md)

## 核心指标

| 指标 | MetricId | 默认选择与匹配 | 算法与边界 |
| --- | --- | --- | --- |
| 调用栈差异 | `callwatch_stack_distance` | `CallwatchStackCounts` + `MatchThreadByStackSet` | `FeaturewiseGini`（`distance`: 空 `0` / 缺 `1`） |
| 调用顺序差异 | `callwatch_call_order_distance` | `CallwatchStackSeq` + `MatchThreadByStackSeq` | `StructuralDiff`（`distance`: 空 `0` / 缺 `1`） |
| 执行事件结构差异 | `nsys_structure_distance` | `NsysTimeline` + `MatchThreadByNsysTimeline` | `StructuralDiff`（`distance`: 空 `0` / 缺 `1`） |

## 模块架构

| 模块 | 职责 |
| --- | --- |
| `execution_data` | `MultiRun[AIInfraExecResult]`、`CallwatchData`、`NsysData`（区分 `$thread_id` 与 `$raw_row_uid`） |
| `thread_matching` | `BuildRunGroupMatches`、`BuildTwoStarThreadMatrix`、`ValidateMatchedThreads` 与匈牙利/KM 求解 |
| `metric_evaluation` | `ThreadFeatureSelector`、`MetricBoundary`、`EvaluateMetric`（单指标完整计算） |
| `evaluation_report` | `DotOutcome`、`BuildEvaluationReport`（全指标同 tag `Dot` 汇总与报告生成） |
| `adapters` / `cli` | `callwatch/1`、`.nsys-rep` / `.sqlite`、`metaops` `.jsonl(.gz)` 解析、`from-dir` 与 Perfetto 双轨导出 |

## 安装

核心包仅依赖 Python 标准库（`>=3.10`）；`StructuralDiff` 依赖 [`lixinqi/rp_expr`](https://github.com/lixinqi/rp_expr)（`2433e655+`）。

```bash
# 核心包
pip install -e .

# 完整依赖（含 lixinqi/rp_expr 与开发工具）
pip install -e ".[rp-expr,dev]"
```

## 快速开始

### 运行预准备 JSON

```bash
sim-evaluator examples/sample_input.json
sim-evaluator examples/sample_input.json --format markdown
sim-evaluator examples/sample_input.json --nsys-matcher MatchThreadByNsysTimeline
```

### 目录一键评估

将 `gt_0..N-1`（Real GPU）与 `sim_0..N-1`（Zero-GPU）的 `callwatch` 和 `nsys` 产物放入同一目录：

```bash
sim-evaluator from-dir ./eval_bundle \
  --format markdown \
  --title "Zero-GPU vs Real GPU" \
  --save-request ./eval_bundle/request.json \
  --output ./eval_bundle/report.md
```

自动识别 `*_cw.json` / `*_callwatch.json` 与 `*.nsys-rep` / `*.sqlite` / `*_nsys.json` / `*.jsonl(.gz)`。

### 导出 Perfetto 对比轨迹

```bash
sim-evaluator perfetto eval_bundle/gt_0.nsys-rep eval_bundle/sim_0.nsys-rep \
  -o eval_bundle/perfetto_full.json.gz

sim-evaluator perfetto eval_bundle/gt_0.nsys-rep eval_bundle/sim_0.nsys-rep \
  -o eval_bundle/perfetto_zoom.json.gz --zoom-start 1000 --zoom-count 140
```

## 契约要点

- **对称采样**：`ground_truth` 与 `simulated` 等长且 $N \ge 2$。
- **线程隔离**：仅 `$thread_id` 行参与匹配与平均；`$raw_row_uid` 非线程行仅保留为参考。
- **双星型对齐**：`BuildTwoStarThreadMatrix` 以 `MultiRun[AIInfraExecResult]` 为唯一业务输入，内部由 `BuildRunGroupMatches` 生成 `GroupRunPairMatches` 并存入 `StarThreadMatrix.group_matches`；两组独立按距离行和最小选中心，再匹配两中心并合并对应列，未匹配列独立保留。
- **缺失与聚合**：单侧缺失按 `distance=1` / `similarity=0` 计入分母，双侧缺失记 `nil` 不入分母；逐参考先对有效线程列等权平均，再在 $N$ 个参考间按 tag 择优；`Dot` 要求全部参与指标同 tag。

## 验证与边界

```bash
ruff check src tests
mypy src
pytest -v
```

- **`.nsys-rep` 自动导出**：需要系统 `PATH` 中具备 `nsys` CLI，或存在更新的同名 `.sqlite` 缓存。
- **`rp_expr` 依赖边界**：`LixinqiRpExprAdapter` 严格对齐 `lixinqi/rp_expr@2433e655`，未安装时显式报错不降级。
- **配套运行时**：Zero-GPU 采集桥接见 [`cklxx/metaops`](https://github.com/cklxx/metaops) 中的 `metaops.sim_eval_bridge`。
