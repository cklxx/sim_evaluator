# AI Infra 仿真通用评估器：指标、权重与本征波动

本文只定义 AI Infra 仿真通用评估器。只有不依赖具体业务目标、用于比较执行过程的通用指标纳入本文；指标计算使用 callwatch、nsys 及实际执行代码差异等数据。

通用指标按预先确定的顺序与权重作一次点积，得到每次比较的加权数值：

$$
S_i=\operatorname{Dot}(v_i,w)=\sum_{m=1}^{M}w_m v_{m,i}
$$

$M$ 为通用指标数量，$v_{m,i}$ 为第 $i$ 次比较中第 $m$ 个指标的数值。权重满足 $w_m\ge0,\qquad\sum_{m=1}^{M}w_m=1$。`Dot` 接收非负有限权重，先按权重总和归一化，再计算数值点积；不归一化指标值，也不改变各指标的大小好坏语义。

真卡与仿真各运行 $N$ 次，$N \ge 2$。真卡组与仿真组分别计算整体指标，描述各自的本征波动或标量统计。每次仿真与全部 $N$ 次真卡逐一计算指标，再依据 `MetricValue` 的大小好坏语义择优，形成 $N$ 个仿真对比结果；不使用相邻真卡批次比较。

## 通用评估器

### `general_metrics_evaluator.viba`

#### `EvaluateGeneralMetrics`

`EvaluateGeneralMetrics` 按固定指标顺序处理 `ground_truths`、`simulated` 和 $N$ 个 `gt_and_sim`。两组输入直接计算整体指标；`gt_and_sim` 保留参考池与仿真的边界，先计算逐参考候选，再按 tag 择优。特征提取、指标计算、选优和聚合依次完成。

```viba
EvaluateGeneralMetrics =
     EvaluationOutcome
  <- $result AIInfraSimResult   { 真卡与仿真各 N 次执行数据 }
  <- $spec EvaluatorSpec        { 通用指标名称、顺序与权重 }
  <- $methods EvaluatorMethods  { 每个指标的提取器与计算规则 }
  <- $extra_data_root_dir str   { 额外数据文件根目录 }
  <- {
       提取器保持 CompareCase 分支与参考顺序；两组输入分别整体计算；gt_and_sim 对每个参考与 compared 计算一个候选，按 MetricValue 的 tag 择优；保存候选、最优值和参考索引；标量分支另由内部 ScalarMean 计算两组原始均值，存入附带统计字段；统计 N 个最优结果，并按固定权重聚合；任何必需结果失败则整体返回 error
     }
```

#### `AIInfraSimResult`

```viba
AIInfraSimResult =
    Object                                 { 同一 workload 的两组执行数据，各包含 N 次运行 }
  * $ground_truth list[AIInfraExecResult]  { 真卡结果，按运行先后排列 }
  * $simulated list[AIInfraExecResult]     { 仿真结果，按运行先后排列 }
  * { len(ground_truth) == len(simulated)；N = len(simulated)；N >= 2 }
```

#### `EvaluatorMethods`

```viba
EvaluatorMethods =
    Object                                         { 通用指标函数集合；一个成员对应一个指标 }
  * $callwatch_stack_distance MetricFunction       { 读取 callwatch；调用栈对称差 }
  * $callwatch_call_order_distance MetricFunction  { 读取 callwatch；调用顺序差 }
  * $nsys_structure_distance MetricFunction        { 读取 nsys；执行事件结构差 }
  * $executed_code_line_difference MetricFunction  { 读取 code_diff；源码文本差异 }
```

每个 `MetricFunction` 包含 `extractor` 与 `calc_metric`。`extractor` 保留输入的对比情形与运行顺序；`calc_metric` 负责一组特征的指标计算。整组输入与逐参考比较使用同一算法、单位和 tag；最终择优由评估器完成。

#### `MetricFunction`

评估器先调用 `extractor`，取得保持 `CompareCase` 结构的单次 `ComparableFeature`。`ground_truths` 与 `simulated` 按原顺序组成整组列表；`gt_and_sim` 将每个参考与 `compared` 组成两样本列表。

调用内置算法前，校验列表中的特征均属于同一分支，且与算法兼容：

- `FeaturewiseGini` 解包 `set_feature`
- `StructuralDiff` 解包 `seq_feature`
- `ScalarStddev` 与 `ScalarCV` 保留 `int_feature` 或 `float_feature` 标签作为 `ScalarMetricFeature`，读取其中的单个数值

集合与序列算法接收解包后的列表；自定义算法接收原始 `ComparableFeature` 列表。分支不一致或不兼容直接返回 error。`StructuralDiff` 的 `gini` 由评估器内部提供。

```viba
MetricFunction =
    Object                     { 一个通用指标的提取器与计算规则；计算规则可为内置名称或自定义函数 }
  * $calc_metric CalcMetric    { 选择内置算法名称，或提供自定义指标函数 }
  * $extractor ExtractFeature  { 按输入运行顺序提取同类可比较特征 }
```

#### `CalcMetric`

集合与序列算法返回 `distance`。标量指标选择 `ScalarStddev` 或 `ScalarCV`：前者的两样本值等于绝对差的一半，后者等于绝对差除以两者之和，均按 `smaller_is_better` 择优。`ScalarMean` 仅用于内部附带统计，不属于 `CalcMetric` 的可选算法，也不参与候选择优或 `Dot`；两组原始均值分别存入 `MetricEvaluation` 的 `scalar_mean` 字段。

```viba
CalcMetric =
    Oneof
  | $custom CustomMetric  { 自定义指标计算函数 }
  | "FeaturewiseGini"     { 集合特征的逐特征归一化 Gini 等权平均 }
  | "StructuralDiff"      { 序列联合折叠后的结构特征差异 }
  | "ScalarStddev"        { 非负标量样本的总体标准差 }
  | "ScalarCV"            { 标准差除以均值；均值为零时按约定处理 }
```

#### `CustomMetric`

```viba
CustomMetric =
     MetricValue
  <- $features list[ComparableFeature]  { 提取器输出的整组同类特征 }
  <- { 按自定义算法计算一个 MetricValue；保留数值范围、单位和大小好坏方向 }
```

#### `MetricValueCalcMap`

```viba
MetricValueCalcMap =
    Object                            { 内置名称到计算函数的固定映射；StructuralDiff.gini 在评估器内部绑定为 FeaturewiseGini }
  * $FeaturewiseGini FeaturewiseGini  { 集合与次数的组内或两样本对比指标 }
  * $StructuralDiff StructuralDiff    { 序列结构与次数指标；调用时内部提供 gini }
  * $ScalarStddev ScalarStddev        { 标量组或两样本的总体标准差 }
  * $ScalarCV ScalarCV                { 标量组或两样本的变异系数 }
```

#### `StructuralDiff`

序列联合折叠与结构特征提取使用 [rp_expr 仓库](https://github.com/lixinqi/rp_expr) 中的 `RpExprParser` 与 `get_unique_symbols_in_lets`。当前核对版本为 [`2433e6553d2d6133d18c15eb533736ce6dd0952d`](https://github.com/lixinqi/rp_expr/blob/2433e6553d2d6133d18c15eb533736ce6dd0952d/rp_expr/get_unique_symbols_in_lets.py)；接口返回 `list[dict[TokenId, int]]`，每段序列对应一个计数字典。具体契约见 [get_unique_symbols_in_lets 说明](https://github.com/lixinqi/rp_expr/blob/main/get_unique_symbols_in_lets.md)。`StructuralDiff` 将各字典直接作为 `MultiSetFeature.elem2counts`，再调用 `FeaturewiseGini`。

`StructuralDiff` 将全部输入序列映射到统一 Primitive ID 字典，使用 `RpExprParser` 联合解析，`window_size=8`、`fold_policy=default`，使相同有序 motif 使用同一 `TokenId`。对联合表达式调用一次 `get_unique_symbols_in_lets`，返回按 body 顺序排列的计数字典，不跨序列合计。每个字典的键为对应 body 的非 root 可达 `TokenId`，值为该 `TokenId` 在该 body 递归展开树中的出现次数；排除所有序列 root，但其 children 仍参与计数。primitive 的次数对应原序列中的出现次数，symbol 的次数对应折叠表达式展开树中的出现次数，并非重新搜索 primitive pattern 的全部匹配次数。按原顺序将每个字典存入一个 `MultiSetFeature.elem2counts`，组成 `SetFeature` 列表并调用 `gini`。无需逐 body 重建表达式、另行提取集合或过滤次数键。空 body 对应空字典，单 primitive body 不被当作 root 删除；全部字典为空时复用 `FeaturewiseGini` 的返回 0 约定。两样本同时比较特征及次数；仅当共享特征次数一致时退化为集合对称差除以并集。

```viba
StructuralDiff =
     MetricValue
  <- $features list[SeqFeature[str | int]]  { N 段有序输入序列；N 至少为 2 }
  <- $gini FeaturewiseGini                  { 转换完成后调用的集合与次数指标函数 }
  <- {
       统一 Primitive ID 字典并联合解析；调用一次 get_unique_symbols_in_lets，取得按输入顺序排列的非 root TokenId 计数字典；每个字典直接存入 MultiSetFeature.elem2counts，保持原顺序组成 SetFeature 列表；调用 gini 并返回其 MetricValue
     }
```

其 `features` 输入常常来自于 `FlattenCompareCase`。

#### `FeaturewiseGini`

设 $N$ 为输入样本数，$U$ 为全部 `elem2counts` 键集合的并集，$c_i(x)$ 为第 $i$ 个样本的 `elem2counts` 中特征 $x$ 的次数，缺失记零。每个特征等权，不用总次数给不同特征加权。$N=2$ 时，每个特征的贡献为两次出现次数的绝对差除以次数之和，再对特征并集等权平均。$P=0$ 表示所有样本的集合与次数相同；$P=1$ 表示每个特征仅存在于一个样本，各样本集合两两不相交。

```viba
FeaturewiseGini =
     MetricValue
  <- $features list[SetFeature[str | int]]  { N 个集合与逐特征次数映射；N 至少为 2 }
  <- { 缺失特征次数记 0；每个特征求所有样本对的次数绝对差之和，除以 (N-1) 与该特征总次数的乘积；再对特征并集等权平均；返回 distance；全部集合为空时返回 0 }
```

$$
g_N(x)=\frac{\sum_{i<j}|c_i(x)-c_j(x)|}{(N-1)\sum_i c_i(x)},\qquad P=\frac{1}{|U|}\sum_{x\in U}g_N(x)
$$

其 `features` 输入常常来自于 `FlattenCompareCase`。

#### `ScalarMean`

```viba
ScalarMean =
     MetricValue
  <- $features list[ScalarMetricFeature]  { N 个非负有限标量；N 至少为 2 }
  <- { 按原始数值求算术均值，返回 smaller_is_better；单位与输入相同 }
```

#### `ScalarStddev`

```viba
ScalarStddev =
     MetricValue
  <- $features list[ScalarMetricFeature]  { N 个非负有限标量；N 至少为 2 }
  <- { 先计算均值，再计算总体标准差 sqrt(sum((s_i-mean)^2)/N)；返回 smaller_is_better；单位与输入相同 }
```

#### `ScalarCV`

```viba
ScalarCV =
     MetricValue
  <- $features list[ScalarMetricFeature]  { N 个非负有限标量；N 至少为 2 }
  <- { 返回总体标准差除以均值，tag 为 smaller_is_better，无单位且不限定上界为 1；均值为 0 时所有样本均为 0，约定返回 0 }
```

$$
\bar s=\frac1N\sum_i s_i,\qquad\sigma=\sqrt{\frac1N\sum_i(s_i-\bar s)^2},\qquad\mathrm{CV}=\frac{\sigma}{\bar s}
$$

#### `ScalarMetricFeature`

```viba
ScalarMetricFeature =
    Oneof
  | $int_feature ScalarFeature[int]      { 按运行顺序排列的非负整数样本 }
  | $float_feature ScalarFeature[float]  { 按运行顺序排列的非负有限浮点样本 }
```

#### `ExtractFeature`

`ground_truths` 与 `simulated` 输出各 $N$ 个单次特征对象，评估器合并其同类样本列表后整体计算。`gt_and_sim` 输出 $N$ 个参考特征对象及一个 `compared` 特征对象，保持两者边界；评估器逐参考构造两样本输入，获得 $N$ 个候选并最终择优。提取器内需要联合去重或折叠时，所有运行共享同一标识上下文，拆回后不得改变顺序与分支。

```viba
ExtractFeature =
     CompareCase[ComparableFeature]
  <- $input CompareCase[AIInfraExecResult]  { 真卡组、仿真组或参考池与一次仿真 }
  <- $extra_data_root_dir str               { 额外数据文件根目录 }
  <- {
       输入输出的 CompareCase 分支、列表长度与顺序一致；每次执行对应一个 ComparableFeature；运行列表只由 CompareCase 保存；需要联合解析时，在同一输入情形内共享标识与解析上下文，再按原运行位置拆回特征；读取解析文件并返回特征，不计算指标或择优
     }
```

#### `CompareCase`

```viba
CompareCase[T] =
    Oneof
  | $gt_and_sim GTAndSim[T]  { 保留全部参考与一次仿真的边界；指标计算后最终择优 }
  | $ground_truths list[T]   { 按运行顺序排列的真卡样本；整组计算 }
  | $simulated list[T]       { 按运行顺序排列的仿真样本；整组计算 }
```

#### `FlattenCompareCase`

```viba
FlattenCompareCase[T] =
  (list[T], CompareCase[int{原有对应元素在输出list 内的下标}])
  <- CompareCase[T]
  <- {
    把CompareCase的内部结构去掉，整理成通用的 list。
    索引是展平后输出列表的下标，用来建立输入元素与输出元素的对应关系，不是输入元素原来的下标。
  }
```

#### `GTAndSim`

```viba
GTAndSim[T] =
    Object                 { 一次仿真运行及其完整参考池；compared 只在这里提供，不重复作为提取器参数 }
  * $ground_truth list[T]  { 非空参考运行列表，保持原始运行顺序 }
  * $compared T            { 本次待比较的仿真执行结果 }
```

#### `ComparableFeature`

```viba
ComparableFeature =
    Oneof
  | $set_feature SetFeature[str | int]   { 每次运行一个集合及其次数映射 }
  | $seq_feature SeqFeature[str | int]   { 每次运行一段有序序列 }
  | $int_feature ScalarFeature[int]      { 每次运行一个非负整数标量 }
  | $float_feature ScalarFeature[float]  { 每次运行一个非负有限浮点标量 }
```

#### `SetFeature`

```viba
SetFeature[T] =
    MultiSetFeature[T] { 一次运行的集合与次数映射；不包含运行列表 }
```

#### `MultiSetFeature`

```viba
MultiSetFeature[T] =
    Object                     { 一次运行的特征及其出现次数；特征集合由字典键提供 }
  * $elem2counts dict[T, int]  { 键为本次运行实际出现的特征；值为正整数；缺失特征在比较时按 0 处理 }
```

#### `SeqFeature`

```viba
SeqFeature[T] =
    list[T] { 一次运行的有序序列；空序列合法 }
```

#### `ScalarFeature`

```viba
ScalarFeature[T] =
    T { 一次运行的单个标量；不包含运行列表 }
```

#### `EvaluationOutcome`

```viba
EvaluationOutcome =
    Oneof
  | $ok EvaluationReport  { 保留细分指标、本征波动、候选值和综合结果 }
  | $error str            { 输入或规则无效，或有参与评分的指标无法计算；不得生成部分总分 }
```

#### `EvaluationReport`

```viba
EvaluationReport =
    Object                                     { 按 M 个指标保存结果；运行维度仅用于 N 个仿真对比结果 }
  * $spec EvaluatorSpec                        { 固定的指标顺序与权重 }
  * $metrics dict[MetricId, MetricEvaluation]  { 键集等于 spec.metric_ids }
  * { metrics 的键数等于 M；每个指标的 comparison_runs 长度为 N }
```

`metrics` 按 `MetricId` 保存 $M$ 个指标。每个 `MetricEvaluation` 包含真卡组结果、仿真组结果和 $N$ 个 `comparison_runs`；第 $i$ 项保存 `simulated[i]` 对全部真卡的候选、最优值与参考索引。`comparison_statistics` 对 $N$ 个 `best_value` 计算均值与总体标准差。`comparison_total_scores` 按同一仿真索引跨指标点积；不同指标允许选中不同参考。全指标聚合结果仍由各 `MetricEvaluation` 携带，三个总分字段均明确表示全指标结果，而非单指标分。

#### `MetricEvaluation`

```viba
MetricEvaluation =
    Object                                      { 一个指标的两组整体结果与 N 次仿真择优结果 }
  * $metric_id MetricId                         { 本指标标识，与 metrics 的键一致 }
  * $ground_truth_value MetricValue             { N 次真卡的整组计算结果 }
  * $simulated_value MetricValue                { N 次仿真的整组计算结果 }
  * $comparison_runs list[MetricRunSample]      { 第 i 项保存第 i 次仿真的候选与最优结果 }
  * $comparison_statistics MetricStatistics     { N 个最优 best_value 的均值、总体标准差与数量 }
  * $ground_truth_total_score DotResult         { 全指标真卡组结果的点积 }
  * $simulated_total_score DotResult            { 全指标仿真组结果的点积 }
  * $comparison_total_scores TotalScoreSamples  { N 个仿真最优值的全指标点积及统计 }
  * $ground_truth_scalar_mean (float | nil)     { 标量指标的真卡原始样本均值；非标量为 nil；不参与择优或 Dot }
  * $simulated_scalar_mean (float | nil)        { 标量指标的仿真原始样本均值；非标量为 nil；不参与择优或 Dot }
```

#### `MetricRunSample`

```viba
MetricRunSample =
    Object                         { 一次仿真对全部参考运行的候选与择优结果 }
  * $simulated_index int           { 仿真运行索引，从 0 开始 }
  * $ground_truth_index int        { 选中的真卡参考索引，从 0 开始 }
  * $candidates list[MetricValue]  { N 个候选，顺序与 ground_truth 一致 }
  * $best_value MetricValue        { candidates 中的最优值；平局选最小参考索引 }
```

#### `MetricStatistics`

```viba
MetricStatistics =
    Object             { 同一指标原始尺度的样本统计 }
  * $mean MetricValue  { 算术均值，保持原指标的 tag 与单位 }
  * $stddev float      { 有限且非负的总体标准差，与原指标同单位 }
  * $count int         { 有效样本数；必须等于预期 N，不能静默跳过失败 }
```

#### `TotalScoreSamples`

先保存每项指标的真卡组值、仿真组值和 $N$ 个仿真最优值。三种结果分别按固定指标顺序作 `Dot`，计算前将非负权重归一化为总和 1；`comparison_total_scores[i]` 聚合各指标对 `simulated[i]` 的最优值。归一化仅作用于权重，不改变指标值的单位与大小好坏方向。真卡组、仿真组的整体结果与仿真逐参考最优结果分别呈现。

```viba
TotalScoreSamples =
    Object                   { N 个仿真最优值的全指标点积及统计 }
  * $values list[DotResult]  { 第 i 项为各指标 comparison_runs[i].best_value 的数值按固定权重点积 }
  * $mean float              { values 的算术均值 }
  * $stddev float            { values 的总体标准差 }
  * { values 长度为 N；所有数值有限；stddev 非负 }
```

#### `DotResult`

```viba
DotResult =
    float { 有限的数值点积结果；范围由输入与权重决定，不默认限定为 0 到 1 }
```

#### `EvaluatorSpec`

```viba
EvaluatorSpec =
    Object                      { 通用指标的选择、顺序与权重；在评估前确定 }
  * $metric_ids list[MetricId]  { 指标维度：按计算顺序排列的 M 个指标标识 }
  * $weights list[float]        { 与 metric_ids 等长、有限且非负的权重；和为 1 }
  * { metric_ids 非空且无重复；每个名称必须对应 methods 中的一个指标函数 }
```

#### `AIInfraExecResult`

```viba
AIInfraExecResult =
    AIInfraExecResultMixin { 一次执行的通用指标数据；具体 Mixin 并列组合 }
  * CallwatchExecMixin
  * NsysExecMixin
  * ExecutedCodeDiffMixin
```

#### `CallwatchExecMixin`

```viba
CallwatchExecMixin =
    AIInfraExecResultMixin    { callwatch 采集并归一化的调用数据 }
  * $callwatch CallwatchData  { 唯一顶层 tag；调用栈对称差和调用顺序差共用 }
```

#### `NsysExecMixin`

```viba
NsysExecMixin =
    AIInfraExecResultMixin  { nsys 采集并归一化的底层执行事件 }
  * $nsys NsysData          { 唯一顶层 tag；保留逻辑执行流及事件顺序 }
```

#### `ExecutedCodeDiffMixin`

```viba
ExecutedCodeDiffMixin =
    AIInfraExecResultMixin  { 实际执行代码的文本差异 }
  * $code_diff str          { 唯一顶层 tag；源码差异文本 }
```

#### `AIInfraExecResultMixin`

```viba
AIInfraExecResultMixin =
    Object { 具体执行结果 Mixin 的共同基类；数据由具体 Mixin 的唯一 tag 承载 }
```

每个具体 Mixin 使用唯一顶层 tag，积类型组合后互不覆盖。多个通用指标可以消费同一个 Mixin；本文只定义通用指标需要的执行数据。

#### `CallwatchData`

```viba
CallwatchData =
    Object                   { 单次执行的 callwatch 数据文件位置 }
  * $relative_file_path str  { callwatch 数据文件相对 extra_data_root_dir 的路径 }
  * { 数据路径由 extra_data_root_dir 与 relative_file_path join 得到；读取与解析由 ExtractFeature 负责 }
  * { 每次执行结果的 relative_file_path 必须互不相同；N 次真卡与 N 次仿真之间也不能复用 }
```

#### `NsysData`

```viba
NsysData =
    Object                   { 单次执行的 nsys 数据文件位置 }
  * $relative_file_path str  { nsys 数据文件相对 extra_data_root_dir 的路径 }
  * { 数据路径由 extra_data_root_dir 与 relative_file_path join 得到；读取与解析由 ExtractFeature 负责 }
  * { 每次执行结果的 relative_file_path 必须互不相同；N 次真卡与 N 次仿真之间也不能复用 }
```

#### `MetricValue`

```viba
MetricValue =
    Oneof
  | $distance float           { 0 到 1 之间，0 表示完全一样，1 表示完全不一样 }
  | $simularity float         { 0 到 1 之间，0 表示完全不一样，1 表示完全一样 }
  | $bigger_is_better float   { 大于等于 0，不限于 0 到 1 之间 }
  | $smaller_is_better float  { 大于等于 0，不限于 0 到 1 之间 }
```

#### `MetricId`

```viba
MetricId =
    str { 通用指标标识：EvaluatorMethods 成员的 tag 名，不带美元符号 }
```

### `helpers.viba`

```viba
import general_metrics_evaluator as evaluator
```

#### `SummarizeMetricValues`

```viba
SummarizeMetricValues =
     evaluator.MetricStatistics
  <- $values list[evaluator.MetricValue]  { 非空、同 tag、同单位的有限样本 }
  <- { 原始数值计算算术均值与总体标准差；均值保留原 tag；标准差不附大小好坏语义 }
```

#### `Dot`

`Dot` 由评估器内部计算：先将非负权重除以权重总和，再与对应位置的数值相乘求和。权重总和必须大于 0。它不属于 `EvaluatorMethods`，不归一化指标值；`EvaluatorSpec` 中权重已要求和为 1，再次归一化不改变其数学含义。

```viba
Dot =
     evaluator.DotResult
  <- $values list[float]   { 非空的有限数值列表 }
  <- $weights list[float]  { 与 values 等长；每项有限且非负；权重总和严格大于 0 }
  <- {
       先计算权重总和 W，再令 normalized_weights[i] = weights[i] / W；返回 sum(values[i] * normalized_weights[i])；全零、负值或非有限权重报错；不改变 values 的尺度
     }
```

#### `ValidateEvaluationInputs`

```viba
ValidateEvaluationInputs =
     ValidationResult
  <- $result evaluator.AIInfraSimResult  { 真卡与仿真各 N 次运行 }
  <- $spec evaluator.EvaluatorSpec       { 指标名称、顺序与权重 }
  <- { 检查两组等长且 N 至少为 2；验证全部运行数据、路径与指标规则；算法分支兼容性在提取后检查；失败不得跳过运行或生成部分总分 }
```

#### `ValidationResult`

```viba
ValidationResult =
    Oneof
  | $ok Object  { 运行时可检查约束全部满足 }
  | $error str  { 首个失败位置与原因，不能被当成可评分样本 }
```

## 核心约束

1. 真卡与仿真各运行 $N$ 次；组内指标直接处理整组特征，不构造相邻比较样本。
2. `gt_and_sim` 对全部参考逐一计算候选，再按 tag 择优：`distance` 与 `smaller_is_better` 取最小值，`simularity` 与 `bigger_is_better` 取最大值；相等取最小参考索引。任一必需候选失败则整体失败。
3. 全部输入、提取结果与计算值必须有效；运行时校验与确定性测试负责数据和数值约束。

## 附录：Viba 描述约定

Viba 描述类型与函数接口。`Object` 表示积类型，`Oneof` 表示和类型；字段与参数使用 tag，花括号保存语义说明。

Viba 仓库：<https://github.com/lixinqi/viba>。本次校验版本：`224aab45967d29b88e9dc6586b21274b11491ea1`。
