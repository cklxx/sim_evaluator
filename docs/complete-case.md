# 完整端到端案例解析

本案例（[`examples/complete_case/multithread_walkthrough.json`](../examples/complete_case/multithread_walkthrough.json)）用一份对称多运行数据（$N = 3$），完整展示 `sim_evaluator` 从跨运行线程匹配、三项白盒距离计算到 `Dot` 总距汇总的每一步中间态与最终输出。

可直接运行复现：

```bash
sim-evaluator examples/complete_case/multithread_walkthrough.json --format markdown
```

## 1. 输入数据设计

本案例模拟 `FSDP2 + DCP` 训练中真实常见的四种现象，全部纳入同一次评测：

- **跨运行 PID/TID 重排**：6 次运行中所有物理线程 `(pid, tid)` 互不相同，验证匹配仅依赖执行特征而非数值相等。
- **可选后台线程抖动**：`GT[0..1]` 与 `Sim[0..1]` 含 `dcp_io` 线程，`GT[2]` 与 `Sim[2]` 不含该线程，验证 `nil` 惩罚（`1.0`）与双空 `(nil, nil)` 剔除分母规则。
- **栈同序异**：`Sim[0]` 的 `autograd` 线程调用栈集合与次数与真卡完全一致（`bwd.gemm × 3`、`nccl.allreduce × 3`），但执行顺序由交替变为批处理，验证 `callwatch_stack_distance = 0` 而 `callwatch_call_order_distance > 0`。
- **分指标默认匹配器**：三项指标分别使用 `MatchThreadByStackSet`、`MatchThreadByStackSeq` 与 `MatchThreadByNsysTimeline`，在同一份输入下可各自选出最优星型中心。

## 2. 双星型线程匹配中间态

| 指标 | GT 中心 | Sim 中心 | 对齐后线程矩阵列含义 |
| --- | --- | --- | --- |
| `callwatch_stack_distance` | `0` | `0` | `col 0 = main`、`col 1 = autograd`、`col 2 = dcp_io`（`GT[2]` 与 `Sim[2]` 为 `nil`） |
| `callwatch_call_order_distance` | `0` | `1` | 同上（`Sim[0]` 因顺序偏差与 `Sim[1]` 距 `0.166667`，故中心自然切换至 `Sim[1]`） |
| `nsys_structure_distance` | `0` | `1` | 同上（CUDA API 序列结构同步捕捉到 `Sim[0]` 的批量化顺序差异） |

## 3. 逐线程距离与参考择优

对 `Sim[0]` 的 `col 1`（`autograd` 线程）：

- **调用栈集合**：双方均为 `{bwd.gemm: 3, nccl.allreduce: 3}`，`FeaturewiseGini = 0.000000`。
- **调用顺序（`rp_expr` 联合折叠）**：真卡交替序列折叠为 `{0: 3, 1: 3, 2: 3}`，仿真批处理序列折叠为 `{0: 3, 1: 3, 2: 1, 5: 1, 6: 1}`，逐特征 Gini 均值为 `(0 + 0 + 0.5 + 1 + 1) / 5 = 0.500000`，三列均值 `(0 + 0.5 + 0) / 3 = 0.166667`。

对 `Sim[2]`（仅 2 个物理线程）：

- 对比 `GT[0]`（3 线程）：`col 2` 为单侧缺失，按 `MetricBoundary.unmatched_value = 1.0` 计入分母，均值 `(0 + 0 + 1) / 3 = 0.333333`。
- 对比 `GT[2]`（2 线程）：`col 2` 为 `(nil, nil)` 不计入分母，均值 `(0 + 0) / 2 = 0.000000`，因此择优命中 `ground_truth_index = 2`。

## 4. 最终 `Dot` 汇总结果

三项等权（`1/3, 1/3, 1/3`）汇总输出：

| 指标 | GT 本征 | Sim 组内 | `Sim[0]`（最佳 GT） | `Sim[1]`（最佳 GT） | `Sim[2]`（最佳 GT） | 对比均值 |
| --- | --- | --- | --- | --- | --- | --- |
| `callwatch_stack_distance` | `0.333333` | `0.333333` | `0.000000` (`GT[0]`) | `0.000000` (`GT[0]`) | `0.000000` (`GT[2]`) | `0.000000` |
| `callwatch_call_order_distance` | `0.333333` | `0.472222` | `0.166667` (`GT[0]`) | `0.000000` (`GT[0]`) | `0.000000` (`GT[2]`) | `0.055556` |
| `nsys_structure_distance` | `0.333333` | `0.472222` | `0.166667` (`GT[0]`) | `0.000000` (`GT[0]`) | `0.000000` (`GT[2]`) | `0.055556` |
| **三项等权 `Dot` 总距** | **`0.333333`** | **`0.425926`** | **`0.111111`** | **`0.000000`** | **`0.000000`** | **`0.037037`** |

全部中间值与最终总距由 [`tests/test_complete_case.py`](../tests/test_complete_case.py) 逐项断言回归。
