# AGENTS.md — `sim_evaluator` Agent Guide

本文件面向协同开发与自动出报告的 AI Agent，约定 `sim_evaluator` 的三指标双星型线程对齐评估链路、`metaops` 采集规范、Perfetto 自动化截图流水线及文档输出标准。

## 1. 仓库边界与定位

- `sim_evaluator` 负责确定性通用评估（`callwatch_stack_distance`、`callwatch_call_order_distance`、`nsys_structure_distance`）与 Perfetto 双轨 Trace 导出，不依赖 GPU，不包含 LLM judge 或业务权重。
- 核心入口 `evaluate_general_metrics(result, spec, methods)` 接收按 `ThreadId = (pid, tid)` 预准备好的 `MultiRun[AIInfraExecResult]`，通过双星型线程匹配对齐各 run 线程后再计算距离。
- 与 Zero-GPU 仿真运行时 [`cklxx/metaops`](https://github.com/cklxx/metaops) 分层协作：`metaops` 负责采集 Real GPU 与 Zero-GPU 双端数据，`sim_evaluator` 负责线程准备、双星型匹配、三指标评分、Markdown 报表与 Perfetto 导出。

## 2. 一键评估工作流

将至少 $N \ge 2$ 组 Real GPU（`gt_0`, `gt_1`, ...）与 Zero-GPU（`sim_0`, `sim_1`, ...）采集产物放入同一目录：

```text
eval_bundle/
├── gt_0_cw.json          # Real GPU callwatch JSON
├── gt_0.nsys-rep         # Real GPU nsys (或 .sqlite)
├── gt_1_cw.json
├── gt_1.nsys-rep
├── sim_0_cw.json         # Zero-GPU callwatch JSON
├── sim_0.nsys-rep        # Zero-GPU nsys NVTX (或 .sqlite / .jsonl.gz)
├── sim_1_cw.json
└── sim_1.nsys-rep
```

一条命令完成线程特征准备、双星型匹配、三项白盒评分、预准备请求 JSON 持久化与 Markdown 报告输出：

```bash
sim-evaluator from-dir ./eval_bundle \
  --format markdown \
  --title "Zero-GPU vs Real GPU" \
  --save-request ./eval_bundle/request.json \
  --output ./eval_bundle/report.md
```

- 三项内置指标默认各自匹配其同源特征（`MatchThreadByStackSet` / `MatchThreadByStackSeq` / `MatchThreadByNsysTimeline`），可通过 `--thread-matcher` 或 `--nsys-matcher` 显式覆盖。
- 导出的 `request.json` 已包含完整的 `thread_id2stack_sets` 与 `row2timeline_data`，可直接跨机运行 `sim-evaluator request.json --format markdown`。

## 3. 采集铁律（协同 `metaops`）

1. **`LD_PRELOAD` 顺序**：严禁将 `LD_PRELOAD=libmetaops_cuda.so` 写在 `nsys profile` 之前，否则会劫持 `nsys` 进程自身并报符号缺失。必须放在 `nsys` 之后通过 `env` 仅注入被测 Python 进程：
   ```bash
   nsys profile -t nvtx --force-overwrite=true -o sim_0 \
     env LD_PRELOAD=/path/to/libmetaops_cuda.so \
         LD_LIBRARY_PATH=/path/to/metaops_libs:$LD_LIBRARY_PATH \
         METAOPS_CUDA_NVTX=1 \
         METAOPS_CUDA_CONTROL_PLANE_CPU=1 \
         python -m callwatch -q -f json -o sim_0_cw.json \
         --allowed-dirs=/path/to/user_workload \
         /path/to/user_workload/train.py
   ```
2. **Real GPU `nsys` 必须开启 `cublas,cudnn` 轨迹**：`nsys profile -t cuda,nvtx,cublas,cudnn ...`，确保闭源库区间被正确标记并由 `canonical_cuda` 剥离，避免与 Zero-GPU 产生虚假 `cudaLaunchKernel` 差异。
3. **`callwatch` 目录隔离**：`--allowed-dirs` 仅包含用户业务代码目录，严禁包含 `metaops/src`；否则会录入仿真器控制面栈帧，造成 `callwatch` 调用栈距离失真。
4. **样本数要求**：Real GPU 与 Zero-GPU 各至少完整采集 $N \ge 2$ 次独立运行，用于量化组内本征波动与双星型中心选择。

## 4. 自动化 Perfetto 截图流水线

Agent 撰写评测报告需要附带真实的 `ui.perfetto.dev` 双轨对比截图时，按以下三步执行：

### 步骤 1：导出双轨 Perfetto Trace

```bash
# 全流程对比轨迹
sim-evaluator perfetto eval_bundle/gt_0.nsys-rep eval_bundle/sim_0.nsys-rep \
  -o eval_bundle/perfetto_full.json.gz

# 稳态局部放大窗口（示例：从第 1000 次 API 调用起取 140 次）
sim-evaluator perfetto eval_bundle/gt_0.nsys-rep eval_bundle/sim_0.nsys-rep \
  -o eval_bundle/perfetto_zoom.json.gz \
  --zoom-start 1000 --zoom-count 140
```

### 步骤 2：无头 Chromium / Playwright 自动截 Retina 图

优先使用本地已登录浏览器工具（如 `ego-browser`）或 Playwright 2x DPR 无头渲染：

```python
from pathlib import Path
from playwright.sync_api import sync_playwright


def capture_perfetto_png(trace_gz: Path, out_png: Path) -> None:
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(
            viewport={"width": 1440, "height": 900},
            device_scale_factor=2,
        )
        page = context.new_page()
        page.goto("https://ui.perfetto.dev", wait_until="networkidle")

        # 通过隐藏文件输入直接加载本地 .json.gz，不依赖公网上传
        page.locator('input[type="file"]').set_input_files(str(trace_gz.resolve()))
        page.wait_for_timeout(4000)

        # 展开所有进程轨道并按 'f' 键自适应视口
        for header in page.locator(".pf-track-shell__title").all()[:4]:
            try:
                header.click(timeout=1000)
            except Exception:
                pass
        page.wait_for_timeout(1000)
        page.keyboard.press("f")
        page.wait_for_timeout(1500)

        out_png.parent.mkdir(parents=True, exist_ok=True)
        page.screenshot(path=str(out_png), full_page=False)
        browser.close()
```

使用交互式浏览器 Agent（如 `ego-browser`）时的等价步骤：
1. 打开 `https://ui.perfetto.dev`。
2. 点击左侧 `Open trace file`，选择导出的 `.perfetto.json.gz`。
3. 展开 `Real GPU — nsys CUPTI` 与 `Zero-GPU — nsys NVTX (MetaOps)` 两条轨道。
4. 聚焦画布后按键盘 `f` 键全屏适配时间轴，截取 `1440×900` 2x PNG。

### 步骤 3：核对图注与数据一致

- 报告中的截图标题与正文数字必须直接来自同一次 `sim-evaluator from-dir` 与 `sim-evaluator perfetto` 输出。
- 禁止使用手绘示意图冒充真实工具截图。

## 5. 开发与文档规范

- **提交前必跑**：
  ```bash
  ruff check src tests && mypy src && pytest -v
  ```
- **术语统一**：统一使用 `Zero-GPU` / `纯 CPU 节点` 与 `调用栈`（不使用“堆栈”）。
- **文档风格**：低信息密度、高认知密度；短句陈述因果与边界；表格每格仅放 1 个核心信息。
- **公开仓库卫生**：禁止在代码、注释、示例或文档中写入内部域名、私密链接或企业邮箱。
