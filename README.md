# sim_evaluator

AI Infra 仿真通用评估器的独立 Python 实现。本仓库仅包含与具体业务目标无关的确定性通用评估核心，按物理线程 `(pid, tid)` 组织特征并通过双星型线程匹配对齐多次运行，不依赖 GPU，不依赖 LLM judge，不包含仿真运行时或业务权重。

- 形式化契约与公式：[docs/general-metrics-evaluator.md](docs/general-metrics-evaluator.md)
- AI Agent 评估与自动截图规范：[AGENTS.md](AGENTS.md)

## 三项通用指标

| 指标名 | MetricId | Tag | 语义摘要 |
| --- | --- | --- | --- |
| 调用栈差异 | `callwatch_stack_distance` | `distance` | `FeaturewiseGini` 逐调用栈等权比较出现与次数 |
| 调用顺序差异 | `callwatch_call_order_distance` | `distance` | `StructuralDiff` 联合折叠后比较完整调用序列模式及次数 |
| 执行事件结构差异 | `nsys_structure_distance` | `distance` | `StructuralDiff` 比较各物理线程的底层执行事件序列结构及次数 |

## 能力范围

| 模块 | 覆盖内容 |
| --- | --- |
| 线程特征模型 | `MultiRun[AIInfraExecResult]`、`CallwatchData`（`stack_counts` + 完整 `stack_seq`）、`NsysData`（`NsysRowId` 区分 `$thread_id` 与 `$raw_row_uid`） |
| 双星型线程匹配 | 匈牙利/KM 最大基数最小成本匹配、`MatchThreadByStackSet`（默认）、`MatchThreadByStackSeq`、`MatchThreadByNsysTimeline`、`BuildTwoStarThreadMatrix`、`CustomMatcher` |
| 缺失与聚合规则 | 线程级 `nil` 缺失计分（`distance=1` / `similarity=0`）、先线程等权平均再跨参考 run 择优、同 tag 校验 `Dot`、严格失败传播 |
| 准备与可视化工具 | `callwatch/1`、`.nsys-rep` / `.sqlite`、`metaops` `.jsonl(.gz)` 线程特征准备、`from-dir` 目录一键评估、Markdown 报表、`perfetto` 双轨导出 |

## 安装

核心包仅依赖 Python 标准库（`>=3.10`）；`StructuralDiff` 依赖 [`lixinqi/rp_expr`](https://github.com/lixinqi/rp_expr)（`2433e655+`）。

```bash
# 仅安装核心包
pip install -e .

# 安装完整依赖（含 lixinqi/rp_expr 与开发测试工具）
pip install -e ".[rp-expr,dev]"
```

## 快速开始

### 1. 运行预准备线程特征 JSON

```bash
# 运行内置多进程/多线程示例（JSON 输出）
sim-evaluator examples/sample_input.json

# 输出为 Markdown 报表
sim-evaluator examples/sample_input.json --format markdown

# 指定 nsys 指标使用 timeline 匹配器
sim-evaluator examples/sample_input.json --nsys-matcher MatchThreadByNsysTimeline
```

### 2. 目录一键准备与评估（`from-dir`）

将采集得到的 `gt_0..N-1`（Real GPU）与 `sim_0..N-1`（Zero-GPU）`callwatch` 与 `nsys` 产物放入同一目录，自动准备按 `(pid, tid)` 组织的线程特征并完成评估：

```bash
sim-evaluator from-dir ./eval_bundle \
  --format markdown \
  --title "Zero-GPU vs Real GPU" \
  --save-request ./eval_bundle/request.json \
  --output ./eval_bundle/report.md
```

支持的文件后缀：
- Callwatch：`*_cw.json`、`*_callwatch.json`、`*.callwatch.json`
- NSYS / CUDA Trace：`*.nsys-rep`、`*.sqlite`、`*_nsys.json`、`*.jsonl`、`*.jsonl.gz`

### 3. 导出 Perfetto 双轨对比 Trace

```bash
# 全量对比
sim-evaluator perfetto eval_bundle/gt_0.nsys-rep eval_bundle/sim_0.nsys-rep \
  -o eval_bundle/perfetto_full.json.gz

# 稳态局部放大窗口
sim-evaluator perfetto eval_bundle/gt_0.nsys-rep eval_bundle/sim_0.nsys-rep \
  -o eval_bundle/perfetto_zoom.json.gz --zoom-start 1000 --zoom-count 140
```

成功时退出码为 `0`；任一校验、线程匹配、特征缺失或指标计算失败时返回非零退出码并明确报错，不输出部分总分。

## 核心契约摘要

- `ground_truth` 与 `simulated` 等长且 $N \ge 2$。
- 每条线程的 `CallwatchThreadData.stack_seq` 保留重复与原始顺序，且各项出现次数与 `stack_counts` 严格一致。
- `NsysData.row2timeline_data` 中仅 `$thread_id` 行参与匹配与线程平均，`$raw_row_uid` 非线程行仅保留为参考数据。
- 双星型线程匹配在真卡组与仿真组内各自按距离矩阵行和最小选中心（平局取最小 run 下标），再匹配两中心并合并对应列；未匹配中心列与非中心独立列均保留为独立列，不静默丢弃。
- 仿真对比先对每个参考 run 的有效线程列等权平均形成 run 候选，再在 $N$ 个参考 run 间按 tag 择优；`Dot` 要求全部参与指标同 tag（`distance`、`similarity`、`bigger_is_better`、`smaller_is_better`），禁止混合 tag。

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
