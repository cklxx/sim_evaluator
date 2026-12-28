# AI Infra 仿真通用评估器：指标、权重与本征波动

本文定义 AI Infra 仿真通用评估器，三项执行过程指标如下。

| 指标名 | MetricId | MetricValue tag | 备注 |
| --- | --- | --- | --- |
| 调用栈差异 | `callwatch_stack_distance` | `distance` | 调用栈及次数；`FeaturewiseGini` 逐特征等权比较。同时比较调用栈是否出现及其调用次数；各调用栈等权，避免高频调用淹没低频差异。 |
| 调用顺序差异 | `callwatch_call_order_distance` | `distance` | 有序调用序列；`StructuralDiff` 联合折叠后比较特征及次数。比较有序调用模式及其次数，不按原序列逐位置对齐；所有输入使用统一标识与联合折叠规则。 |
| 执行事件结构差异 | `nsys_structure_distance` | `distance` | 底层执行事件序列；`StructuralDiff` 比较结构特征及次数。比较事件序列中的有序结构及次数；不直接将时间戳或单次事件耗时作为结构差异。 |

三项默认返回 `distance`，越小越接近。标量统计可独立报告；如作为参与聚合的指标，必须显式返回 `MetricValue`，并与其他参与指标使用相同 tag。`Dot` 不转换单位或尺度。

通用指标按预先确定的顺序与权重作一次点积，得到每次比较的加权数值：

$$
S_i=\operatorname{Dot}(v_i,w)=\sum_{m=1}^{M}w_m v_{m,i}
$$

$M$ 为参与聚合的指标数。一次 `Dot` 的全部 `MetricValue` 必须具有相同 sum type tag：`distance`、`similarity`、`bigger_is_better` 或 `smaller_is_better` 四选一。所有数值必须有限且满足各分支范围；仅 `distance` 与 `similarity` 限定在 0 到 1。权重非负，先归一化再求内积。`Dot` 不改变单位、尺度或大小好坏方向，不能混合 tag。

真卡与仿真各运行 $N$ 次，$N$ 至少为 2。一次运行包含多个进程及其线程，输入按 `ThreadId` 保存已准备特征。真卡组与仿真组分别两两匹配，以组内匹配距离总和最小的 run 为星型中心；再匹配两个中心并合并矩阵。组内逐线程计算后等权平均；每个仿真对每个真卡参考也先平均线程指标，形成 $N$ 个候选后在 run 间择优。原 run 顺序用于索引，不再强制指定跨组匹配边。

## 通用评估器

### `general_metrics_evaluator.viba`

#### `EvaluateGeneralMetrics`：评估总入口

`EvaluateGeneralMetrics` 接收已准备的线程特征。先分别构造真卡、仿真两个星型，再匹配两个中心，合并为线程矩阵；不指定最后一次真卡与第一次仿真直接匹配。矩阵确定后，仍先对线程值求平均，再在参考 run 间择优，最后跨指标计算 `Dot`。

```viba
EvaluateGeneralMetrics =
     EvaluationOutcome
  <- $result MultiRun[AIInfraExecResult]  { 已准备好的真卡与仿真各 N 次线程特征 }
  <- $spec EvaluatorSpec                  { 指标名称、顺序与权重 }
  <- $methods EvaluatorMethods            { 各指标的线程匹配与计算规则 }
  <- {
       校验输入；各组两两匹配并选中心，建立两个星型矩阵；
       匹配两个中心并合并矩阵，按列取得线程特征；
       组内逐线程计算再平均；逐参考先线程平均再在 run 间择优；
       保存匹配过程、逐线程值及候选结果，再按同 tag 计算 Dot
     }
```

#### `EvaluatorMethods`：外部指定的计算方法

```viba
EvaluatorMethods =
    Object                                         { 通用指标函数集合；一个成员对应一个指标 }
  * $callwatch_stack_distance MetricFunction       { 读取 callwatch；调用栈对称差 }
  * $callwatch_call_order_distance MetricFunction  { 读取 callwatch；调用顺序差 }
  * $nsys_structure_distance MetricFunction        { 读取 nsys；执行事件结构差 }
```

每个 `MetricFunction` 包含 `thread_matcher` 与 `calc_metric`。匹配器给出跨运行线程列，`calc_metric` 只计算一个线程列的指标；线程平均和参考 run 择优由评估器完成。输入必须事先准备好调用栈计数、完整调用序列及 nsys 线程 timeline。

#### `MetricFunction`：线程匹配与线程级指标计算

评估器先使用 `ThreadMatcher` 建立统一线程矩阵，再依据每个 run 的 `ThreadId` 从字典取出对应特征，组成 `ComparableCase`。匹配列编号不是任一 run 的物理 `ThreadId`。组内对每列的 $N$ 次运行计算指标；仿真对比对每个参考 run 逐列计算两样本指标，先平均线程值，再择优参考 run。缺失线程不能跳过或冒充真实空线程。内置算法按 `set_feature`、`seq_feature` 或标量分支校验并解包；`StructuralDiff` 的 `gini` 由内部提供。

```viba
MetricFunction =
    Object                         { 一个指标的线程匹配配置与线程级计算规则 }
  * $thread_matcher ThreadMatcher  { 内置匹配器名称、自定义匹配器或默认匹配器 }
  * $calc_metric CalcMetric        { 对同一匹配线程列的组内或两样本特征计算指标 }
  * { 先匹配线程，再计算线程值，线程等权平均后在参考 run 间择优；同一指标使用固定匹配配置、算法、单位与 tag }
```

#### `ThreadMatcher`：双星型线程匹配

输入准备阶段保证同一次运行的 callwatch 与 nsys 采用同一进程、线程标识域。它们共享 `ThreadId` 时可复用同一匹配器生成的线程矩阵，但不以跨 run 的 pid 或 tid 数值相等判断线程对应。某线程仅被一侧采集时，另一侧保留缺失状态；非线程 nsys 行不纳入匹配。使用不同匹配配置的指标分别保存自身矩阵。

```viba
ThreadMatcher =
    Oneof
  | $custom CustomMatcher        { 自定义线程对匹配方法，仍按两个星型构造矩阵 }
  | "MatchThreadByStackSet"      { 使用调用栈键集合的线程对距离 }
  | "MatchThreadByStackSeq"      { 使用完整调用栈序列的线程对距离 }
  | "MatchThreadByNsysTimeline"  { 使用线程 timeline 序列的线程对距离 }
  | nil                          { 默认使用 MatchThreadByStackSet }
```

#### `ThreadMatcherMap`：内置双星型匹配算法映射

```viba
ThreadMatcherMap =
    Object                                                { 内置匹配名称到函数的固定映射 }
  * $MatchThreadByStackSet MatchThreadByStackSet          { 调用栈集合匹配器 }
  * $MatchThreadByStackSeq MatchThreadByStackSeq          { 调用栈序列匹配器 }
  * $MatchThreadByNsysTimeline MatchThreadByNsysTimeline  { 线程事件序列匹配器 }
```

#### `MatchThreadByStackSet`：按 callwatch 的调用栈集合匹配

```viba
MatchThreadByStackSet =
     MatchedThreadMatrix
  <- $input MultiRun[AIInfraExecResult]  { 真卡与仿真各 N 次已准备的线程特征 }
  <- {
       用调用栈及次数的 FeaturewiseGini 绑定内部 MatchRunPair；
       将 input 交给 BuildTwoStarThreadMatrix，内部复用该算法依赖
     }
  <- $build_matrix BuildTwoStarThreadMatrix
```

#### `MatchThreadByStackSeq`：按 callwatch 的调用栈序列匹配

```viba
MatchThreadByStackSeq =
     MatchedThreadMatrix
  <- $input MultiRun[AIInfraExecResult]  { 真卡与仿真各 N 次已准备的线程特征 }
  <- {
       用完整调用栈序列的 StructuralDiff 绑定内部 MatchRunPair；
       将 input 交给 BuildTwoStarThreadMatrix，内部复用该算法依赖
     }
  <- $build_matrix BuildTwoStarThreadMatrix
```

#### `MatchThreadByNsysTimeline`：按 nsys 每行 timeline 匹配

```viba
MatchThreadByNsysTimeline =
     MatchedThreadMatrix
  <- $input MultiRun[AIInfraExecResult]  { 真卡与仿真各 N 次已准备的线程特征 }
  <- {
       用线程 timeline 序列的 StructuralDiff 绑定内部 MatchRunPair；
       将 input 交给 BuildTwoStarThreadMatrix，内部复用该算法依赖
     }
  <- $build_matrix BuildTwoStarThreadMatrix
```

#### `BuildTwoStarThreadMatrix`：选择两组中心并构建线程匹配矩阵

```viba
BuildTwoStarThreadMatrix =
     MatchedThreadMatrix
  <- $input MultiRun[AIInfraExecResult]               { 唯一业务输入：真卡与仿真各 N 次线程特征 }
  <- {
       分别对 input.ground_truth 与 input.simulated 调用 build_ground_matches；
       将两个 GroupRunPairMatches 直接存入 TwoGroupRunPairMatches 的对应字段；
       从各组匹配距离选 RunIndex 中心，建立 StarThreadMatrix；
       用相同 MatchRunPair 匹配两个中心并合并，保留全部未匹配线程
     }
  <- $build_ground_matches BuildRunGroupMatches       { 内部依赖；分别生成真卡组与仿真组的 GroupRunPairMatches，共用 match_run_pair }
  <- $match_run_pair MatchRunPair                     { 内部算法依赖；由三个具体匹配函数绑定，不要求调用者提供 }
```

#### `TwoGroupRunPairMatches`：两组运行的匹配结果

```viba
TwoGroupRunPairMatches =
    Object                               { 真卡组与仿真组各自的完整组内匹配结果 }
  * $ground_truth GroupRunPairMatches    { 对 input.ground_truth 调用组内匹配函数所得的单个结果 }
  * $simulated GroupRunPairMatches       { 对 input.simulated 调用组内匹配函数所得的单个结果 }
  * { ground_truth.run_count == simulated.run_count；各结果直接保存，不套运行列表 }
```

#### `BuildRunGroupMatches`：内部组内两两匹配

```viba
BuildRunGroupMatches =
     GroupRunPairMatches
  <- $runs list[AIInfraExecResult]  { 单组运行，按原始下标排列，至少两次 }
  <- {
       遍历 RunPairIndices 对应的全部 i 小于 j 的 run 对；
       用 match_run_pair 生成并缓存 RunPairThreadMatch；
       保存 run_count 与完整匹配表，返回 GroupRunPairMatches
     }
  <- $match_run_pair MatchRunPair   { 内部依赖；与公共双星型构造及中心匹配使用同一绑定 }
```

#### `MatchRunPair`：两次运行的线程匹配接口

```viba
MatchRunPair =
     RunPairThreadMatch
  <- $runs Pair[AIInfraExecResult]  { 待匹配的两次运行；first、second 保持调用顺序 }
  <- {
       用绑定的线程对距离构造成本，求一对一线程匹配；
       返回总体距离、实际匹配对及两侧未匹配线程；
       距离与覆盖规则沿用正文，不选择星型中心
     }
```

#### `CustomMatcher`：自定义匹配函数

```viba
CustomMatcher =
     MatchedThreadMatrix
  <- $input MultiRun[AIInfraExecResult]  { 两组已准备的线程特征 }
  <- {
       绑定自定义 MatchRunPair，交给 BuildTwoStarThreadMatrix；
       公共构造函数内部生成两组匹配表、选中心并合并矩阵
     }
```

#### `CalcMetric`：内置指标算法名称或自定义函数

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

#### `CustomMetric`：自定义计算函数

```viba
CustomMetric =
     MetricValue
  <- $features list[ComparableFeature]  { 一个匹配线程列的同类、实际存在的组内或两样本特征 }
  <- {
       按自定义规则返回同 tag、同单位的 MetricValue；
       未匹配处理由外层规则负责，不将缺失混同为真实空特征
     }
```

#### `MetricValueCalcMap`：内置指标算法名称到函数的固定映射

```viba
MetricValueCalcMap =
    Object                            { 内置名称到计算函数的固定映射；StructuralDiff.gini 在评估器内部绑定为 FeaturewiseGini }
  * $FeaturewiseGini FeaturewiseGini  { 集合与次数的组内或两样本对比指标 }
  * $StructuralDiff StructuralDiff    { 序列结构与次数指标；调用时内部提供 gini }
  * $ScalarStddev ScalarStddev        { 标量组或两样本的总体标准差 }
  * $ScalarCV ScalarCV                { 标量组或两样本的变异系数 }
```

#### `StructuralDiff`：序列联合折叠后的结构差异

序列联合折叠与结构特征提取使用 [rp_expr 仓库](https://github.com/lixinqi/rp_expr) 中的 `RpExprParser` 与 `get_unique_symbols_in_lets`。当前核对版本为 [`2433e6553d2d6133d18c15eb533736ce6dd0952d`](https://github.com/lixinqi/rp_expr/blob/2433e6553d2d6133d18c15eb533736ce6dd0952d/rp_expr/get_unique_symbols_in_lets.py)；接口返回 `list[dict[TokenId, int]]`，每段序列对应一个计数字典。具体契约见 [get_unique_symbols_in_lets 说明](https://github.com/lixinqi/rp_expr/blob/main/get_unique_symbols_in_lets.md)。`StructuralDiff` 将各字典直接作为 `MultiSetFeature.elem2counts`，再调用 `FeaturewiseGini`。

`StructuralDiff` 将全部输入序列映射到统一 Primitive ID 字典，使用 `RpExprParser` 联合解析，`window_size=8`、`fold_policy=default`，使相同有序 motif 使用同一 `TokenId`。对联合表达式调用一次 `get_unique_symbols_in_lets`，返回按 body 顺序排列的计数字典，不跨序列合计。每个字典的键为对应 body 的非 root 可达 `TokenId`，值为该 `TokenId` 在该 body 递归展开树中的出现次数；排除所有序列 root，但其 children 仍参与计数。primitive 的次数对应原序列中的出现次数，symbol 的次数对应折叠表达式展开树中的出现次数，并非重新搜索 primitive pattern 的全部匹配次数。按原顺序将每个字典存入一个 `MultiSetFeature.elem2counts`，组成 `SetFeature` 列表并调用 `gini`。无需逐 body 重建表达式、另行提取集合或过滤次数键。空 body 对应空字典，单 primitive body 不被当作 root 删除；全部字典为空时复用 `FeaturewiseGini` 的返回 0 约定。两样本同时比较特征及次数；仅当共享特征次数一致时退化为集合对称差除以并集。

```viba
StructuralDiff =
     MetricValue
  <- $features list[SeqFeature[str | int]]  { N 段有序输入序列；N 至少为 2 }
  <- $gini FeaturewiseGini                  { 转换完成后调用的集合与次数指标函数 }
  <- {
       统一 Primitive ID 字典并联合解析；
       调用一次 get_unique_symbols_in_lets，取得按输入顺序排列的非 root TokenId 计数字典；
       每个字典直接存入 MultiSetFeature.elem2counts，保持原顺序组成 SetFeature 列表；
       调用 gini 并返回其 MetricValue
     }
```

`FlattenComparableCase` 可用于同一输入情形内的统一标识与联合转换；计算指标前须按 `indexes` 恢复匹配列与 run 对应关系，不得把所有线程合并成一份运行特征。

#### `FeaturewiseGini`：集合特征的逐特征相对波动

设 $N$ 为输入样本数，$U$ 为全部 `elem2counts` 键集合的并集，$c_i(x)$ 为第 $i$ 个样本的 `elem2counts` 中特征 $x$ 的次数，缺失记零。每个特征等权，不用总次数给不同特征加权。$N=2$ 时，每个特征的贡献为两次出现次数的绝对差除以次数之和，再对特征并集等权平均。$P=0$ 表示所有样本的集合与次数相同；$P=1$ 表示每个特征仅存在于一个样本，各样本集合两两不相交。

```viba
FeaturewiseGini =
     MetricValue
  <- $features list[SetFeature[str | int]]  { N 个集合与逐特征次数映射；N 至少为 2 }
  <- {
       缺失特征次数记 0；每个特征求所有样本对的次数绝对差之和，除以 (N-1) 与该特征总次数的乘积；
       再对特征并集等权平均；返回 distance；全部集合为空时返回 0
     }
```

$$
g_N(x)=\frac{\sum_{i<j}|c_i(x)-c_j(x)|}{(N-1)\sum_i c_i(x)},\qquad P=\frac{1}{|U|}\sum_{x\in U}g_N(x)
$$

`FlattenComparableCase` 可用于同一输入情形内的统一标识与联合转换；计算指标前须按 `indexes` 恢复匹配列与 run 对应关系，不得把所有线程合并成一份运行特征。

#### `ScalarMean`：非负标量的平均水平

```viba
ScalarMean =
     MetricValue
  <- $features list[ScalarMetricFeature]  { N 个非负有限标量；N 至少为 2 }
  <- { 按原始数值求算术均值，返回 smaller_is_better；单位与输入相同 }
```

#### `ScalarStddev`：非负标量的组内波动

```viba
ScalarStddev =
     MetricValue
  <- $features list[ScalarMetricFeature]  { N 个非负有限标量；N 至少为 2 }
  <- {
       先计算均值，再计算总体标准差 sqrt(sum((s_i-mean)^2)/N)；
       返回 smaller_is_better；单位与输入相同
     }
```

#### `ScalarCV`：非负标量的相对波动

```viba
ScalarCV =
     MetricValue
  <- $features list[ScalarMetricFeature]  { N 个非负有限标量；N 至少为 2 }
  <- {
       返回总体标准差除以均值，tag 为 smaller_is_better，无单位且不限定上界为 1；
       均值为 0 时所有样本均为 0，约定返回 0
     }
```

$$
\bar s=\frac1N\sum_i s_i,\qquad\sigma=\sqrt{\frac1N\sum_i(s_i-\bar s)^2},\qquad\mathrm{CV}=\frac{\sigma}{\bar s}
$$

#### `ScalarMetricFeature`：标量算法接受的输入分支

```viba
ScalarMetricFeature =
    Oneof
  | $int_feature ScalarFeature[int]      { 单个线程的一次非负整数样本 }
  | $float_feature ScalarFeature[float]  { 单个线程的一次非负有限浮点样本 }
```

#### `FlattenComparableCase`：展平 ComparableCase 的内部结构成列表

```viba
FlattenComparableCase[T] =
     FlattenedComparableCase[T]
  <- $input ComparableCase[T]  { 已按线程列组织的组内或参考对比情形 }
  <- {
       按输入分支展平非 nil 元素；匹配后按列编号与原 run 顺序，匹配前按 Pair.first、Pair.second 顺序；
       indexes 保存输入位置对应的输出下标；
       缺失位置保留 nil，不占 data 元素；逐元素转换须保持 data 长度和顺序
     }
```

#### `FlattenedComparableCase`：数据定义

```viba
FlattenedComparableCase[T] =
    Object                        { 通用数据列表与输入位置到输出位置的关联 }
  * $data list[T]                 { 仅包含实际存在的特征 }
  * $indexes ComparableCase[int]  { 每个整数是对应元素在 data 中的下标；nil 保留未匹配位置 }
```

`FlattenComparableCase` 的 `data` 仅保存实际存在的元素，`indexes` 中的整数是对应元素在输出 `data` 中的下标。后续逐元素或联合转换须保持长度、次序，再按 `indexes` 恢复线程列、run 和 `compared` 的关联；`nil` 不占 `data` 元素。该结构只保存对应关系，不决定匹配或择优。

#### `ComparableCase`：各种可对比情形

```viba
ComparableCase[T] =
    Oneof
  | $thread_matched dict[int, ThreadwiseComparableCase[T]]  { 键为统一匹配列下标，对应 MatchedThreadMatrix 某一列；值保留该列各 run 的特征及缺失位置 }
  | $thread_unmatched ThreadwiseComparableCase[T]           { 匹配前的候选线程对；由 to_be_matched 三分支区分比较来源 }
```

#### `ComparableFeature`：单个线程的可比特征

```viba
ComparableFeature =
    Oneof
  | $set_feature SetFeature[str | int]   { 一次运行中一个线程的特征与次数 }
  | $seq_feature SeqFeature[str | int]   { 一次运行中一个线程的完整有序序列 }
  | $int_feature ScalarFeature[int]      { 一次运行中一个线程的非负整数标量 }
  | $float_feature ScalarFeature[float]  { 一次运行中一个线程的非负有限浮点标量 }
```

#### `SetFeature`：单个线程的集合与次数

```viba
SetFeature[T] =
    MultiSetFeature[T] { 一次运行的集合与次数映射；不包含运行列表 }
```

#### `MultiSetFeature`：一次运行的集合与次数

```viba
MultiSetFeature[T] =
    Object                     { 一次运行的特征及其出现次数；特征集合由字典键提供 }
  * $elem2counts dict[T, int]  { 键为本次运行实际出现的特征；值为正整数；缺失特征在比较时按 0 处理 }
```

#### `SeqFeature`：单个线程的完整序列

```viba
SeqFeature[T] =
    list[T] { 一次运行的有序序列；空序列合法 }
```

#### `ScalarFeature`：单个线程的标量

```viba
ScalarFeature[T] =
    T { 一次运行的单个标量；不包含运行列表 }
```

#### `EvaluationOutcome`：成功结果或不可评估原因

```viba
EvaluationOutcome =
    Oneof
  | $ok EvaluationReport  { 保留细分指标、本征波动、候选值和综合结果 }
  | $error str            { 输入或规则无效，或有参与评分的指标无法计算；不得生成部分总分 }
```

#### `EvaluationReport`：各指标的组内结果与仿真对比结果

```viba
EvaluationReport =
    Object                                     { 按 M 个指标保存结果；运行维度仅用于 N 个仿真对比结果 }
  * $spec EvaluatorSpec                        { 固定的指标顺序与权重 }
  * $metrics dict[MetricId, MetricEvaluation]  { 键集等于 spec.metric_ids }
  * { metrics 的键数等于 M；每个指标的 comparison_runs 长度为 N }
```

`metrics` 按 `MetricId` 保存 $M$ 个指标。每个 `MetricEvaluation` 包含真卡组结果、仿真组结果和 $N$ 个 `comparison_runs`；第 $i$ 项保存 `simulated[i]` 对全部真卡的候选、最优值与参考索引。`comparison_statistics` 对 $N$ 个 `best_value` 计算均值与总体标准差。`comparison_total_scores` 按同一仿真索引跨指标点积；不同指标允许选中不同参考。全指标聚合结果仍由各 `MetricEvaluation` 携带，三个总分字段均明确表示全指标结果，而非单指标分。每个指标另保存 `matched_threads`、两组逐线程值；每次仿真保存各参考的 `candidate_thread_values`。`candidates` 与 `best_value` 均为线程平均后的 run 指标，不是逐线程最优值的平均。

#### `MetricEvaluation`：一个指标的全部计算结果

```viba
MetricEvaluation =
    Object                                                 { 一个指标的两组整体结果与 N 次仿真择优结果 }
  * $metric_id MetricId                                    { 本指标标识，与 metrics 的键一致 }
  * $ground_truth_value MetricValue                        { N 次真卡的整组计算结果 }
  * $simulated_value MetricValue                           { N 次仿真的整组计算结果 }
  * $comparison_runs list[MetricRunSample]                 { 第 i 项保存第 i 次仿真的候选与最优结果 }
  * $comparison_statistics MetricStatistics                { N 个最优 best_value 的均值、总体标准差与数量 }
  * $ground_truth_total_score DotResult                    { 全指标真卡组结果的点积 }
  * $simulated_total_score DotResult                       { 全指标仿真组结果的点积 }
  * $comparison_total_scores TotalScoreSamples             { N 个仿真最优值的全指标点积及统计 }
  * $ground_truth_scalar_mean (float | nil)                { 各实际线程先按 N 次真卡求原始样本均值，再对完整线程列等权平均；非标量为 nil；不参与择优或 Dot }
  * $simulated_scalar_mean (float | nil)                   { 各实际线程先按 N 次仿真求原始样本均值，再对完整线程列等权平均；非标量为 nil；不参与择优或 Dot }
  * $matched_threads MatchedThreadMatrix                   { 本指标的两组星型、中心匹配与最终线程矩阵 }
  * $ground_truth_thread_values list[(MetricValue | nil)]  { K 列真卡组指标；整组均不存在的列为 nil，不参加该组平均 }
  * $simulated_thread_values list[(MetricValue | nil)]     { K 列仿真组指标；整组均不存在的列为 nil }
```

#### `MatchedThreadMatrix`：线程匹配结果

```viba
MatchedThreadMatrix =
    Object                                              { 真卡星型、仿真星型及中心匹配合并后的线程矩阵 }
  * $ground_truth_star StarThreadMatrix                 { 真卡组内独立选择中心并建立的矩阵 }
  * $simulated_star StarThreadMatrix                    { 仿真组内独立选择中心并建立的矩阵 }
  * $center_thread_pairs list[Pair[ThreadId]]           { 两中心的实际线程匹配；first 为真卡，second 为仿真 }
  * $thread_id_matrix MultiRun[list[(ThreadId | nil)]]  { 合并后真卡与仿真各 N 行，每行均为 K 列 }
  * { 每列至少存在一个真实线程；本 run 的每个线程恰好出现一次，不可复制或静默丢弃 }
  * { 只有中心匹配提供的对应列可跨组合并；其他列独立保留，在另一组补 nil }
```

#### 线程匹配、缺失计分与聚合顺序

每次 run 的候选线程取 callwatch 线程键与 nsys 线程行键的并集；仅真实线程行参与。对两 run 的线程构造成本矩阵：集合与次数方法用 `FeaturewiseGini`，序列方法用 `StructuralDiff`。使用匈牙利或 KM 完成最大基数、最小成本的一对一匹配；不设置额外相似度阈值。未匹配线程单独保留，匹配特征数据缺失是输入错误。每个无序 run 对只求解一次，反向复用同一关系，避免平局产生不一致。

真卡组与仿真组分别建立完全图：每个点是一条 run，任意两个不同点间先求一次线程匹配并保存匹配关系，边权是该两 run 的总体匹配距离。中心 run 取与本组所有点距离总和最小者，即距离矩阵行和最小者；平局取最小原始 run 下标。中心只用于线程对齐，不替代后续对全部真卡参考 run 的评分择优。

总体匹配距离定义为已匹配线程对的成本总和，加上未匹配线程数，再除以已匹配线程对数与未匹配线程数之和；双方均无线程时距离为 0。距离范围为 0 到 1，按无序 run 对构造对称矩阵，对角为 0。中心根据这些匹配距离选择，不能按矩阵只统计匹配成功的线程而遗漏未匹配线程。

组内矩阵以中心线程为列：中心与每个其他 run 直接匹配，沿中心对应关系填入该 run 的线程，没有对应则填 `nil`。非中心 run 中未匹配到任何中心线程的线程各自新增独立列，其他 run 在此列填 `nil`；不把这些线程静默删除，也不依靠非中心 run 之间的边推断它们属于同一列。所有行保持原 run 下标，最后补齐组内统一列数。

两个组内矩阵先独立确定，不因跨组评分改变中心或重做组内匹配。对两个中心 run 的线程按同一方法求匹配；每个实际中心线程对合并两侧对应的中心列。未匹配的中心列与中心行本来为 `nil` 的独立列不跨组推断对应，保留各自一列，在另一组所有行补 `nil`。保留每组原始行顺序，合并后真卡与仿真各 $N$ 行均为 $K$ 列。每个真实线程仍只出现一次；不通过拼接 run 的先后次序指定桥接对象。

内置匹配的最终列先按真卡中心线程标识排序，再排列仿真未合并中心列，最后按组别、原 run 下标及线程标识排列独立列。线程对平局使用固定 `ThreadId` 顺序。组内未出现在中心的线程不会因缺少中心对应而丢弃；它们在后续比较中按已有 `nil` 规则参与计分。

三个 `to_be_matched` 分支只计算候选线程对距离：`to_be_matched_gt` 用于真卡组内边，`to_be_matched_sim` 用于仿真组内边，`to_be_matched_gt_and_sim` 用于两个中心之间的边。它们不表示匹配已经成功；线程匹配器基于全部候选距离完成指派，得到 `thread_matched` 分支使用的最终列。`FlattenComparableCase` 保留分支及输出下标关联，匹配前 `Pair` 顺序与匹配后矩阵索引不能混为一谈。

计算阶段，某列只有一侧存在的两样本比较按完全未匹配计分：`distance=1`、`similarity=0`，且计入线程平均分母；两侧均不存在的列标为 `nil`，不属于这个比较对象。真实存在的空特征仍按指标算法计算。`bigger_is_better`、`smaller_is_better` 没有通用的有限最差值，自定义指标必须预先定义该值，否则此指标在出现缺失线程时返回 `error`，不能静默忽略或使用任意大数。

组内指标只使用本组至少一次存在的线程列；其中任一 run 缺失则该列按完全未匹配计分，完整列才调用组内算法。整组不存在的列不计入该组分母。每个参考 run 与仿真 run 的平均分母是两者至少一侧存在的列数，缺失一侧的列必须计入。双方均无线程时，三项默认 `distance=0`；采集失败不是合法空输入。标量附带均值仅对完整线程列计算，存在不完整列时该附带字段为 `nil`，不以剔除缺失线程后得到的均值冒充完整统计。

每个参考 run 先对上述线程列等权求平均，形成一个候选，然后在 $N$ 个候选中择优。整组结果也是先逐线程计算再平均。不得逐线程选择不同参考 run 后再平均。保留线程矩阵及每个候选的逐线程值，才能解释匹配和择优结果。

### `helpers.viba`

```viba
import general_metrics_evaluator as evaluator
```

#### `StarThreadMatrix`：一组运行的星型线程矩阵

```viba
StarThreadMatrix =
    Object                                        { 一组运行的两两匹配与中心星型矩阵 }
  * $group_matches GroupRunPairMatches            { 内部生成的组内匹配表；键是 run 下标对，值含距离与线程对应 }
  * $center_run_index RunIndex                    { 本组距离行和最小的 run 下标；平局取最小下标 }
  * $pairwise_distances list[list[float]]         { group_matches 派生的 N 乘 N 对称距离矩阵，对角为 0 }
  * $run_thread_ids list[list[(ThreadId | nil)]]  { N 行等长；列由中心线程或未匹配的非中心线程建立 }
  * { 矩阵行数等于 group_matches.run_count，center_run_index 在本组范围内 }
  * { 每个真实线程在本 run 行恰好出现一次；缺失位置为 nil，非线程 nsys 行不参与 }
```

#### `GroupRunPairMatches`：一组运行的匹配结果

```viba
GroupRunPairMatches =
    Object                                           { 公共函数内部产生的单组两两匹配数据 }
  * $run_count int                                   { 本组运行次数 N，至少为 2 }
  * $matches dict[RunPairIndices, RunPairThreadMatch] { 键为组内 run 下标对；值是这两次运行的距离与线程匹配 }
  * { 键恰好覆盖 0 <= first_run < second_run < run_count，条目数为 N(N-1)/2 }
  * { 值的 thread_pairs 与 unmatched 分别对应键的 first_run 和 second_run }
```

#### `RunPairIndices`：组内运行下标对

```viba
RunPairIndices =
    Object                 { 一组内两个不同 run 的有序下标，构成一条无序匹配边的规范键 }
  * $first_run RunIndex    { 较小的组内 run 下标 }
  * $second_run RunIndex   { 较大的组内 run 下标 }
  * { first_run < second_run；两个下标在对应 GroupRunPairMatches 的范围内 }
```

#### `RunIndex`：运行下标

```viba
RunIndex =
    int { 某一组运行列表内从 0 开始的非负下标；不是 process id 或 thread id }
```

`BuildTwoStarThreadMatrix` 的业务输入只有 `MultiRun[AIInfraExecResult]`。组内匹配表由 `BuildRunGroupMatches` 内部生成，结果类型是 `GroupRunPairMatches`；分别对真卡与仿真调用后得到 `TwoGroupRunPairMatches`。`ground_truth` 与 `simulated` 各保存一个完整组内结果，不使用 list 包装。调用者不再准备匹配表。

`RunPairIndices` 使用 `first_run`、`second_run` 两个 `RunIndex`，明确指向组内运行列表，不是 `ThreadId`。`RunPairThreadMatch.thread_pairs` 才保存物理线程标识对。`StarThreadMatrix` 同时保存 `group_matches`、`center_run_index` 和线程矩阵，将“组内两两匹配—选中心—建立星型”的关系落实到字段。

`MatchRunPair` 位于公共函数自身 hint 之后，是具体匹配方法绑定的内部算法依赖，不是用户准备的数据输入。`BuildRunGroupMatches` 和两个中心间匹配使用同一绑定。反向读取组内缓存时交换线程对和未匹配列表方向；不再次求解或伪造缺失匹配。

#### `RunPairThreadMatch`：一次 run 对的匹配结果

```viba
RunPairThreadMatch =
    Object                              { 两次运行的一对一匹配及其总体距离 }
  * $distance float                     { 0 到 1 的总体匹配距离，包括未匹配线程；双方均空为 0 }
  * $thread_pairs list[Pair[ThreadId]]  { first 属于第一 run，second 属于第二 run；各侧线程不重复 }
  * $unmatched_first list[ThreadId]     { 第一 run 未匹配的线程 }
  * $unmatched_second list[ThreadId]    { 第二 run 未匹配的线程 }
  * { 匹配线程与未匹配线程互斥，恰好覆盖各 run 的候选线程；不丢弃真实线程 }
```

#### `MultiRun`：多次运行数据

```viba
MultiRun[T] =
    Object                 { 同一 workload 的两组执行数据，各包含 N 次运行 }
  * $ground_truth list[T]  { 真卡结果，按运行先后排列 }
  * $simulated list[T]     { 仿真结果，按运行先后排列 }
  * { len(ground_truth) == len(simulated)；N = len(simulated)；N >= 2 }
```

#### `MetricRunSample`：一次运行样本中的指标结果

```viba
MetricRunSample =
    Object                                                    { 一次仿真对全部参考运行的候选与择优结果 }
  * $simulated_index int                                      { 仿真运行索引，从 0 开始 }
  * $ground_truth_index int                                   { 选中的真卡参考索引，从 0 开始 }
  * $candidates list[MetricValue]                             { N 个线程平均后的候选，顺序与 ground_truth 一致 }
  * $best_value MetricValue                                   { 先对每个参考的有效线程列求均值，再从 candidates 中择优；平局选最小参考索引 }
  * $candidate_thread_values list[list[(MetricValue | nil)]]  { N 个参考各有 K 个线程值；两侧均不存在的列为 nil }
```

#### `MetricStatistics`：统计结果

```viba
MetricStatistics =
    Object             { 同一指标原始尺度的样本统计 }
  * $mean MetricValue  { 算术均值，保持原指标的 tag 与单位 }
  * $stddev float      { 有限且非负的总体标准差，与原指标同单位 }
  * $count int         { 有效样本数；必须等于预期 N，线程平均后的 run 值；不能静默跳过失败 }
```

#### `TotalScoreSamples`：N 次比较的全指标总评分

先保存三项指标的逐线程结果和线程平均后的两组结果、$N$ 个仿真最优结果，再按指标顺序与固定权重执行 `Dot`。`candidates` 是每个参考 run 的线程平均值，`best_value` 从这些 run 候选中择优，`comparison_total_scores[i]` 聚合对应 `simulated[i]` 的各指标 `best_value`。附带原始标量统计不参与这三个默认 `distance` 总分。

```viba
TotalScoreSamples =
    Object                   { N 个仿真最优值的全指标点积及统计 }
  * $values list[DotResult]  { 第 i 项为各指标 comparison_runs[i].best_value 保留 tag，校验同 tag 后按归一化权重点积 }
  * $mean float              { values 的算术均值 }
  * $stddev float            { values 的总体标准差 }
  * { values 长度为 N；所有数值有限；stddev 非负 }
```

#### `DotResult`：点积的数值结果

```viba
DotResult =
    float { 有限加权结果；范围和方向由参与聚合的统一 MetricValue tag 决定；仅 distance 与 similarity 限定为 0 到 1 }
```

#### `EvaluatorSpec`：不可事后修改的评分规则

```viba
EvaluatorSpec =
    Object                      { 通用指标的选择、顺序与权重；在评估前确定 }
  * $metric_ids list[MetricId]  { 指标维度：按计算顺序排列的 M 个指标标识 }
  * $weights list[float]        { 与 metric_ids 等长、有限且非负的权重；和为 1 }
  * { metric_ids 非空且无重复；每个名称必须对应 methods 中的一个指标函数；所有参与聚合结果必须使用同一 MetricValue tag；各指标使用预先固定的单位与尺度 }
```

#### `AIInfraExecResult`：具体 Mixin 的积类型

```viba
AIInfraExecResult =
    AIInfraExecResultMixin { 一次执行的通用指标数据；具体 Mixin 并列组合 }
  * CallwatchExecMixin
  * NsysExecMixin
```

#### `CallwatchExecMixin`：通用 callwatch 数据

```viba
CallwatchExecMixin =
    AIInfraExecResultMixin    { callwatch 采集并归一化的调用数据 }
  * $callwatch CallwatchData  { 唯一顶层 tag；调用栈对称差和调用顺序差共用 }
```

#### `NsysExecMixin`：底层执行事件

```viba
NsysExecMixin =
    AIInfraExecResultMixin  { nsys 采集并归一化的底层执行事件 }
  * $nsys NsysData          { 唯一顶层 tag；保留逻辑执行流及事件顺序 }
```

#### `AIInfraExecResultMixin`：具体 Mixin 的基类

```viba
AIInfraExecResultMixin =
    Object { 具体执行结果 Mixin 的共同基类；数据由具体 Mixin 的唯一 tag 承载 }
```

每个具体 Mixin 使用唯一顶层 tag，积类型组合后互不覆盖。多个通用指标可以消费同一个 Mixin；本文只定义通用指标需要的执行数据。

#### `CallwatchData`：单次执行的数据

```viba
CallwatchData =
    Object                                                     { 已提取的单次运行 callwatch 线程特征 }
  * $thread_id2stack_sets dict[ThreadId, CallwatchThreadData]  { 键含进程与线程 ID；每个线程保留集合、次数与完整序列 }
```

#### `CallwatchThreadData`：数据定义

```viba
CallwatchThreadData =
    Object                        { 单个线程已提取的调用栈特征 }
  * $stack_counts dict[str, int]  { 键为完整调用栈；值为正整数调用次数；keys 提供集合视图 }
  * $stack_seq list[str]          { 每次调用的完整调用栈序列；保留重复与原始顺序，不仅保留首次出现 }
  * { stack_seq 中各栈的出现次数与 stack_counts 一致；真实空线程可返回空字典和空序列 }
```

#### `NsysData`：已准备好的单次运行事件数据

```viba
NsysData =
    Object                                                { 已提取的单次运行 nsys 行数据 }
  * $row2timeline_data dict[NsysRowId, NsysTimelineData]  { 线程行用于匹配及指标；非线程行仅保留为原始参考数据 }
```

#### `NsysTimelineData`：nsys 时序数据

```viba
NsysTimelineData =
    list[str { range 名称 }] { 一个线程按原顺序准备好的事件序列 }
```

#### `MetricId`：通用指标标识

```viba
MetricId =
    str { 通用指标标识：EvaluatorMethods 成员的 tag 名，不带美元符号 }
```

#### `ThreadwiseComparableCase`：一个匹配列的可比数据

线程级位置的 `nil` 表示该 run 没有匹配到对应线程，区别于实际存在但特征为空的线程。`ThreadwiseComparableCase` 使用 `T | nil` 保存这些位置；`FlattenedComparableCase.indexes` 中对应位置同样保留 `nil`，非缺失整数始终是输出 `data` 的下标。

```viba
ThreadwiseComparableCase[T] =
    Oneof
  | $gt_and_sim GTAndSim[(T | nil)]    { 一次仿真与全部真卡；nil 表示该 run 未匹配到此列线程 }
  | $ground_truths list[(T | nil)]     { 按原运行顺序排列的真卡组线程特征 }
  | $simulated list[(T | nil)]         { 按原运行顺序排列的仿真组线程特征 }
  | $to_be_matched_gt Pair[T]          { 真卡组内两 run 的候选线程对，用于两两匹配与选中心 }
  | $to_be_matched_sim Pair[T]         { 仿真组内两 run 的候选线程对，用于两两匹配与选中心 }
  | $to_be_matched_gt_and_sim Pair[T]  { 两个星型中心的候选线程对，用于合并矩阵 }
```

#### `Pair`：一对元素

```viba
Pair[T] =
    Object     { 一对同类型的元素 }
  * $first T   { 第一个元素 }
  * $second T  { 第二个元素 }
```

#### `GTAndSim`：一次仿真与参考运行池

```viba
GTAndSim[T] =
    Object                 { 一次仿真线程特征与全部真卡参考线程特征 }
  * $ground_truth list[T]  { N 个参考，保持原真卡运行顺序 }
  * $compared T            { 当前仿真运行的对应线程特征 }
```

#### `NsysRowId`：单次运行的 nsys 行标识

```viba
NsysRowId =
    Oneof
  | $thread_id ThreadId  { 对应一次运行中的物理线程 }
  | $raw_row_uid int     { 单次运行内的非线程行标识；不纳入线程匹配或线程平均 }
```

#### `ThreadId`：单次运行的进程与线程标识

```viba
ThreadId =
    (int { process id }, int { thread id }) { 仅在一次运行内标识物理线程；跨 run 通过特征匹配 }
```

#### `MetricValue`：范围与大小好坏语义

```viba
MetricValue =
    Oneof
  | $distance float           { 0 到 1 之间，0 表示完全一样，1 表示完全不一样 }
  | $similarity float         { 0 到 1 之间，0 表示完全不一样，1 表示完全一样 }
  | $bigger_is_better float   { 大于等于 0，不限于 0 到 1 之间 }
  | $smaller_is_better float  { 大于等于 0，不限于 0 到 1 之间 }
```

#### `SummarizeMetricValues`：原始尺度上的均值与标准差

```viba
SummarizeMetricValues =
     evaluator.MetricStatistics
  <- $values list[evaluator.MetricValue]  { 非空、同 tag、同单位的有限样本 }
  <- { 原始数值计算算术均值与总体标准差；均值保留原 tag；标准差不附大小好坏语义 }
```

#### `Dot`：明确数值输入输出

`Dot` 接收保留 tag 的 `MetricValue` 列表，检查全部 tag 一致并满足该分支的数值范围，再归一化权重计算内积。四种 tag 均可参与，不隐式转换方向、单位或尺度。

```viba
Dot =
     evaluator.DotResult
  <- $values list[evaluator.MetricValue]  { 非空；所有 sum type tag 一致；数值有限且满足对应分支范围 }
  <- $weights list[float]                 { 与 values 等长；非负有限；总和严格大于 0 }
  <- {
       校验全部 tag 相同，且为 distance、similarity、bigger_is_better 或 smaller_is_better；
       检查各分支范围；归一化权重后求内积；混合 tag、全零权重或非法数值返回 error；不转换指标尺度
     }
```

#### `ValidateEvaluationInputs`：验证不等于 lint

```viba
ValidateEvaluationInputs =
     ValidationResult
  <- $result evaluator.MultiRun[evaluator.AIInfraExecResult]  { 真卡与仿真各 N 次运行 }
  <- $spec evaluator.EvaluatorSpec                            { 指标名称、顺序与权重 }
  <- {
       检查两组等长且 N 至少为 2；验证已准备的线程特征、调用次数、完整序列与指标规则；
       验证两组距离矩阵、中心选择、星型匹配、中心合并与矩阵覆盖、线程唯一性、nil 规则与算法分支兼容性；
       失败不得跳过运行或生成部分总分
     }
```

#### `ValidationResult`：输入验证结果

```viba
ValidationResult =
    Oneof
  | $ok Object  { 运行时可检查约束全部满足 }
  | $error str  { 首个失败位置与原因，不能被当成可评分样本 }
```

## 核心约束

1. 真卡与仿真各运行 $N$ 次；组内指标直接处理整组特征，不构造按相邻真卡差异定义的基线样本。
2. `gt_and_sim` 对全部参考逐一计算候选，再按 tag 择优：`distance` 与 `smaller_is_better` 取最小值，`similarity` 与 `bigger_is_better` 取最大值；相等取最小参考索引。任一必需候选失败则整体失败。
3. 全部已准备输入、两组星型匹配及中心合并结果与计算值必须有效；运行时校验与确定性测试负责数据和数值约束。

## 附录：Viba 描述约定

Viba 描述类型与函数接口。`Object` 表示积类型，`Oneof` 表示和类型；字段与参数使用 tag，花括号保存语义说明。

Viba 仓库：<https://github.com/lixinqi/viba>。本次校验版本：`224aab45967d29b88e9dc6586b21274b11491ea1`。
