# sim_evaluator

AI Infra 仿真通用评估器的独立 Python 实现。本仓库仅包含与具体业务目标无关的确定性通用评估核心，不依赖 GPU，不依赖 LLM judge，不包含仿真运行时或业务权重。

完整形式化契约与公式见 [docs/general-metrics-evaluator.md](docs/general-metrics-evaluator.md)。

## 能力范围

| 模块 | 覆盖内容 |
| --- | --- |
| 类型与校验 | `AIInfraSimResult`、`EvaluatorSpec`、`CompareCase`、`FlattenCompareCase`、`ComparableFeature`、`MultiSetFeature`、`MetricValue`、`ValidateEvaluationInputs` |
| 内置指标 | `FeaturewiseGini`、`StructuralDiff`、`ScalarMean`、`ScalarStddev`、`ScalarCV`、`Dot`、`SummarizeMetricValues` |
| 评估编排 | 整组本征波动计算、逐参考候选、按 tag 择优、平局取最小索引、$N$ 次统计、全指标点积、严格失败传播 |
| 指标注册 | 可扩展 `EvaluatorMethods`，默认提供 4 项通用指标，支持新增内置或自定义指标 |
| 数据适配器 | `callwatch/1` JSON、`nsys-timeline/1` JSON、`nsys` SQLite / `.nsys-rep`（`raw_threads` 与 `canonical_cuda` 双模式）、`code_diff` 文本差异解析器 |

## 安装

核心包仅依赖 Python 标准库（`>=3.10`）；`StructuralDiff` 的默认实现依赖 [`lixinqi/rp_expr`](https://github.com/lixinqi/rp_expr)（`2433e655+`，引入 `numpy` 与 `torch`）。

```bash
# 仅安装核心包（不含 rp_expr）
pip install -e .

# 安装完整依赖（含 lixinqi/rp_expr 与开发测试工具）
pip install -e ".[rp-expr,dev]"
```

## 输入 JSON 格式

CLI 接收包含 `spec` 与 `result` 的 JSON 文件；权重由调用方在 `spec` 中预先固定，评估器不内置业务权重。

```json
{
  "extra_data_root_dir": "sample_data",
  "nsys_mode": "raw_threads",
  "nsys_thread_name": "execute",
  "spec": {
    "metric_ids": [
      "callwatch_stack_distance",
      "callwatch_call_order_distance",
      "nsys_structure_distance",
      "executed_code_line_difference"
    ],
    "weights": [0.25, 0.25, 0.25, 0.25]
  },
  "result": {
    "ground_truth": [
      {
        "callwatch": {"relative_file_path": "gt_0_callwatch.json"},
        "nsys": {"relative_file_path": "gt_0_nsys.json"},
        "code_diff": ""
      },
      {
        "callwatch": {"relative_file_path": "gt_1_callwatch.json"},
        "nsys": {"relative_file_path": "gt_1_nsys.json"},
        "code_diff": ""
      }
    ],
    "simulated": [
      {
        "callwatch": {"relative_file_path": "sim_0_callwatch.json"},
        "nsys": {"relative_file_path": "sim_0_nsys.json"},
        "code_diff": ""
      },
      {
        "callwatch": {"relative_file_path": "sim_1_callwatch.json"},
        "nsys": {"relative_file_path": "sim_1_nsys.json"},
        "code_diff": ""
      }
    ]
  }
}
```

输入约束摘要：

- `ground_truth` 与 `simulated` 等长且 $N \ge 2$。
- 全部 $2N$ 次运行的 `callwatch.relative_file_path` 互不相同，`nsys.relative_file_path` 互不相同，且均须位于 `extra_data_root_dir` 之下。
- `spec.metric_ids` 非空、无重复、不带 `$` 前缀；`spec.weights` 非负有限且和为 `1.0`。
- `MetricValue` 的四个 tag 严格遵循契约拼写：`distance`、`simularity`、`bigger_is_better`、`smaller_is_better`。

## NSYS 解析模式

`nsys` 适配器支持 `.json`（`nsys-timeline/1`）、`.sqlite` 与 `.nsys-rep`（自动调用 `nsys export --type=sqlite` 并复用最新同名 `.sqlite` 缓存），提供两种解析模式：

- **`raw_threads`（默认）**：按 `(pid, tid)` 严格分线程解析 `NVTX_EVENTS`、`CUPTI_ACTIVITY_KIND_RUNTIME` 与 `OSRT_API`，禁止跨线程合并。
- **`canonical_cuda`**：面向真卡 GPU（CUPTI）与 Zero-GPU 仿真（NVTX）的跨端对比。统一规范化 CUDA Runtime API 版本后缀，自动剥离闭源库（`cuBLAS`、`NCCL`、`cuDNN v9`）内部子调用，并稳定输出 `main`、`autograd` 与 `cuda_runtime` 逻辑轨迹。

## 运行示例

```bash
# 运行内置合成示例
sim-evaluator examples/sample_input.json

# 对比真实 .nsys-rep / SQLite（真卡 CUPTI vs Zero-GPU NVTX）
sim-evaluator request.json --nsys-mode canonical_cuda --nsys-thread cuda_runtime

# 模块入口
python -m sim_evaluator examples/sample_input.json
```

成功时返回 `{"ok": ...}` 且退出码为 `0`；任一校验、提取或必需指标计算失败时返回 `{"error": "..."}` 且退出码为 `1`，不产生部分总分。

## 测试与静态检查

```bash
pytest -v
ruff check src tests
mypy src
```

## 边界说明

- **`.nsys-rep` 自动导出**：直接传入 `.nsys-rep` 时需系统 `PATH` 中具备 `nsys` CLI（或存在更新的同名 `.sqlite` 缓存）；若无 `nsys` 环境，可先在采集机执行 `nsys export --type=sqlite` 后再传入 `.sqlite`。
- **`rp_expr` 依赖边界**：`LixinqiRpExprAdapter` 严格对齐 `lixinqi/rp_expr@2433e655`（单次调用 `get_unique_symbols_in_lets` 返回 `list[dict[TokenId, int]]`）；未安装或不兼容时显式报错，不以近似算法静默降级。
- **扩展方式**：仓库不内置具体业务权重或 LLM judge；新增通用指标通过 `EvaluatorMethods.register` 扩展。
