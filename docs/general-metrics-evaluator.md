# AI Infra 仿真通用评估器：指标、权重与本征波动

本文定义 AI Infra 仿真通用评估器，三项执行过程指标如下。

| 指标名 | MetricId | MetricValue tag | 备注 |
|-|-|-|-|
| 调用栈差异 | callwatch_stack_distance | distance | 调用栈及次数；FeaturewiseGini 逐特征等权比较。同时比较调用栈是否出现及其调用次数；各调用栈等权，避免高频调用淹没低频差异。 |
| 调用顺序差异 | callwatch_call_order_distance | distance | 有序调用序列；StructuralDiff 联合折叠后比较特征及次数。比较有序调用模式及其次数，不按原序列逐位置对齐；所有输入使用统一标识与联合折叠规则。 |
| 执行事件结构差异 | nsys_structure_distance | distance | 底层执行事件序列；StructuralDiff 比较结构特征及次数。比较事件序列中的有序结构及次数；不直接将时间戳或单次事件耗时作为结构差异。 |

三项默认返回 distance，越小越接近。标量统计可独立报告；如作为参与聚合的指标，必须显式返回 MetricValue，并与其他参与指标使用相同 tag。Dot 不转换单位或尺度。

通用指标按预先确定的顺序与权重作一次点积，得到每次比较的加权数值：

$$S_i=\operatorname{Dot}(v_i,w)=\sum_{m=1}^{M}w_m v_{m,i}$$

M 为参与聚合的指标数。一次 Dot 的全部 MetricValue 必须具有相同 sum type tag：distance、similarity、bigger_is_better 或 smaller_is_better 四选一。所有数值必须有限且满足各分支范围；仅 distance 与 similarity 限定在 0 到 1。权重非负，先归一化再求内积。Dot 不改变单位、尺度或大小好坏方向，不能混合 tag。

真卡与仿真各运行 N 次，N 至少为 2。一次运行包含多个进程及其线程，输入按 ThreadId 保存已准备特征。真卡组与仿真组分别两两匹配，以组内匹配距离总和最小的 run 为星型中心；再匹配两个中心并合并矩阵。组内逐线程计算后等权平均；每个仿真对每个真卡参考也先平均线程指标，形成 N 个候选后在 run 间择优。原 run 顺序用于索引，不再强制指定跨组匹配边。

## 通用评估器

### `general_metrics_evaluator.viba`

```viba
import execution_data as data
import metric_evaluation as metrics
import evaluation_report as report
```

#### `EvaluateGeneralMetrics`：评估总入口

EvaluateGeneralMetrics 先验证输入与参与指标配置，再按 MetricId 调用 EvaluateMetric。每个 MetricComputation 已含线程矩阵、两组指标、N 个候选及择优结果，但不含全指标总分。全部指标就绪后，BuildEvaluationReport 执行 Dot 并组合为最终 MetricEvaluation；任何失败只返回 EvaluationOutcome.error。

```viba
EvaluateGeneralMetrics =
     EvaluationOutcome
  <- $result MultiRun[AIInfraExecResult]  { 已准备的真卡与仿真各 N 次线程特征 }
  <- $spec EvaluatorSpec                 { 参与指标的名称、顺序与权重 }
  <- $methods EvaluatorMethods           { 特征来源、匹配、指标算法及边界规则 }
  <- {
       验证 result、spec 与 methods；按 spec.metric_ids 调用 evaluate_metric；
       逐个解包 MetricComputationOutcome；error 直接返回，ok 按 MetricId 保存交给 build_report；
       任一步契约校验或计算失败均返回 error，不生成占位总分或部分报告
     }
  <- $evaluate_metric metrics.EvaluateMetric         { 内部依赖；生成不含全指标总分的单指标计算结果 }
  <- $build_report report.BuildEvaluationReport     { 内部依赖；全部指标就绪后计算总分并生成最终报告 }
```

#### `ValidateEvaluationInputs`：校验运行数据与指标配置

```viba
ValidateEvaluationInputs =
     data.ValidationResult
  <- $result MultiRun[AIInfraExecResult]  { 真卡与仿真各 N 次运行 }
  <- $spec EvaluatorSpec                            { 指标顺序与权重 }
  <- $methods EvaluatorMethods                      { 参与指标的完整计算配置 }
  <- {
       检查两组等长且 N 至少为 2、特征次数与序列一致；
       检查 spec.metric_ids 对应的 feature_selector、calc_metric 与 boundary 兼容；
       只验证参与指标及匹配器要求的准备字段；来源缺失不能作为未匹配线程；
       不验证尚未生成的匹配矩阵，也不提前运行匹配或指标算法
     }
```

```viba
MultiRun[T] =
    data.MultiRun[T]

AIInfraExecResult =
    data.AIInfraExecResult

EvaluatorSpec =
    data.EvaluatorSpec

EvaluatorMethods =
    metrics.EvaluatorMethods

EvaluationOutcome =
    report.EvaluationOutcome

EvaluationReport =
    report.EvaluationReport
```

### `execution_data.viba`

#### `MultiRun`：多次运行数据

```viba
MultiRun[T] =
    Object                 { 同一 workload 的两组执行数据，各包含 N 次运行 }
  * $ground_truth list[T]  { 真卡结果，按运行先后排列 }
  * $simulated list[T]     { 仿真结果，按运行先后排列 }
  * { len(ground_truth) == len(simulated)；N = len(simulated)；N >= 2 }
```

#### `RunIndex`：运行下标

```viba
RunIndex =
    int { 某一组运行列表内从 0 开始的非负下标；不是 process id 或 thread id }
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

#### `NsysTimelineData`：nsys时序数据

```viba
NsysTimelineData =
    list[str { range 名称 }] { 一个线程按原顺序准备好的事件序列 }
```

#### `MetricId`：通用指标标识

```viba
MetricId =
    str { 通用指标标识：EvaluatorMethods 成员的 tag 名，不带美元符号 }
```

#### `Pair`：一对元素

```viba
Pair[T] =
    Object     { 一对同类型的元素 }
  * $first T   { 第一个元素 }
  * $second T  { 第二个元素 }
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

#### `ValidationResult`：输入验证结果

```viba
ValidationResult =
    Oneof
  | $ok Object  { 运行时可检查约束全部满足 }
  | $error str  { 首个失败位置与原因，不能被当成可评分样本 }
```

### `thread_matching.viba`

```viba
import execution_data as data
```

#### `ThreadMatcher`：双星型线程匹配

输入准备阶段保证同一次运行的 callwatch 与 nsys 采用同一进程、线程标识域。它们共享 ThreadId 时可复用同一匹配器生成的线程矩阵，但不以跨 run 的 pid 或 tid 数值相等判断线程对应。某线程仅被一侧采集时，另一侧保留缺失状态；非线程 nsys 行不纳入匹配。使用不同匹配配置的指标分别保存自身矩阵。

```viba
ThreadMatcher =
    Oneof
  | $custom CustomMatcher        { 自定义线程对匹配方法，仍按两个星型构造矩阵 }
  | "MatchThreadByStackSet"      { 使用调用栈及次数的 FeaturewiseGini 线程对距离 }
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
  <- $input data.MultiRun[data.AIInfraExecResult]  { 真卡与仿真各 N 次已准备的线程特征 }
  <- {
       用调用栈及次数的 FeaturewiseGini绑定内部 MatchRunPair；
       将 input 交给 BuildTwoStarThreadMatrix，内部复用该算法依赖
     }
  <- $build_matrix BuildTwoStarThreadMatrix
```

#### `MatchThreadByStackSeq`：按 callwatch 的调用栈序列匹配

```viba
MatchThreadByStackSeq =
     MatchedThreadMatrix
  <- $input data.MultiRun[data.AIInfraExecResult]  { 真卡与仿真各 N 次已准备的线程特征 }
  <- {
       用完整调用栈序列的 StructuralDiff绑定内部 MatchRunPair；
       将 input 交给 BuildTwoStarThreadMatrix，内部复用该算法依赖
     }
  <- $build_matrix BuildTwoStarThreadMatrix
```

#### `MatchThreadByNsysTimeline`：按 nsys 每行timeline匹配

```viba
MatchThreadByNsysTimeline =
     MatchedThreadMatrix
  <- $input data.MultiRun[data.AIInfraExecResult]  { 真卡与仿真各 N 次已准备的线程特征 }
  <- {
       用线程 timeline 序列的 StructuralDiff绑定内部 MatchRunPair；
       将 input 交给 BuildTwoStarThreadMatrix，内部复用该算法依赖
     }
  <- $build_matrix BuildTwoStarThreadMatrix
```

#### `BuildTwoStarThreadMatrix`：选择两组中心并构建线程匹配矩阵

```viba
BuildTwoStarThreadMatrix =
     MatchedThreadMatrix
  <- $input data.MultiRun[data.AIInfraExecResult]  { 唯一业务输入：真卡与仿真各 N 次线程特征 }
  <- {
       分别对 input.ground_truth 与 input.simulated 调用 build_ground_matches；
       将两个 GroupRunPairMatches 直接存入 TwoGroupRunPairMatches 的对应字段；
       从各组匹配距离选 RunIndex 中心，建立 StarThreadMatrix；
       用相同 MatchRunPair 匹配两个中心并合并，保留全部未匹配线程
     }
  <- $build_ground_matches BuildRunGroupMatches { 内部依赖；分别生成真卡组与仿真组的 GroupRunPairMatches，共用 match_run_pair }
  <- $match_run_pair MatchRunPair  { 内部算法依赖；由三个具体匹配函数绑定，不要求调用者提供 }
```

BuildTwoStarThreadMatrix 的业务输入只有 MultiRun[AIInfraExecResult]。组内匹配表由 BuildRunGroupMatches 内部生成，结果类型是 GroupRunPairMatches；分别对真卡与仿真调用后得到 TwoGroupRunPairMatches。ground_truth 与 simulated 各保存一个完整组内结果，不使用 list 包装。调用者不再准备匹配表。

#### `TwoGroupRunPairMatches`：两组运行的匹配结果

```viba
TwoGroupRunPairMatches =
    Object                             { 真卡组与仿真组各自的完整组内匹配结果 }
  * $ground_truth GroupRunPairMatches  { 对 input.ground_truth 调用组内匹配函数所得的单个结果 }
  * $simulated GroupRunPairMatches     { 对 input.simulated 调用组内匹配函数所得的单个结果 }
  * { ground_truth.run_count == simulated.run_count；各结果直接保存，不套运行列表 }
```

#### `BuildRunGroupMatches`：内部组内两两匹配

```viba
BuildRunGroupMatches =
     GroupRunPairMatches
  <- $runs list[data.AIInfraExecResult]  { 单组运行，按原始下标排列，至少两次 }
  <- {
       遍历 RunPairIndices 对应的全部 i 小于 j 的 run 对；
       用 match_run_pair 生成并缓存 RunPairThreadMatch；
       保存 run_count 与完整匹配表，返回 GroupRunPairMatches
     }
  <- $match_run_pair MatchRunPair  { 内部依赖；与公共双星型构造及中心匹配使用同一绑定 }
```

MatchRunPair 位于公共函数自身 hint 之后，是具体匹配方法绑定的内部算法依赖，不是用户准备的数据输入。BuildRunGroupMatches 和两个中心间匹配使用同一绑定。反向读取组内缓存时交换线程对和未匹配列表方向；不再次求解或伪造缺失匹配。

#### `MatchRunPair`：两次运行的线程匹配接口

```viba
MatchRunPair =
     RunPairThreadMatch
  <- $runs data.Pair[data.AIInfraExecResult]  { 待匹配的两次运行；first、second 保持调用顺序 }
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
  <- $input data.MultiRun[data.AIInfraExecResult]  { 两组已准备的线程特征 }
  <- {
       绑定自定义 MatchRunPair，交给 BuildTwoStarThreadMatrix；
       公共构造函数内部生成两组匹配表、选中心并合并矩阵
     }
```

#### `ValidateMatchedThreads`：验证已生成的线程矩阵

```viba
ValidateMatchedThreads =
     data.ValidationResult
  <- $result data.MultiRun[data.AIInfraExecResult]  { 用于核对线程覆盖与原始 run 下标 }
  <- $matrix MatchedThreadMatrix                    { 已完成两组星型与中心合并的实际结果 }
  <- {
       验证组内匹配覆盖、距离矩阵、中心范围、中心行和最小及星型列对应关系；
       核对两组各 N 行且列数相同、每个真实线程在本 run 恰好出现一次；
       核对跨组仅按中心线程对合并，独立列保留且缺失位置为 nil；
       不重新求解匹配，不把自定义匹配器返回的矩阵直接当作合法输入
     }
```

#### `MatchedThreadMatrix`：线程匹配结果

```viba
MatchedThreadMatrix =
    Object                                                        { 真卡星型、仿真星型及中心匹配合并后的线程矩阵 }
  * $ground_truth_star StarThreadMatrix                           { 真卡组内独立选择中心并建立的矩阵 }
  * $simulated_star StarThreadMatrix                              { 仿真组内独立选择中心并建立的矩阵 }
  * $center_thread_pairs list[data.Pair[data.ThreadId]]           { 两中心的实际线程匹配；first 为真卡，second 为仿真 }
  * $thread_id_matrix data.MultiRun[list[(data.ThreadId | nil)]]  { 合并后真卡与仿真各 N 行，每行均为 K 列 }
  * { 每列至少存在一个真实线程；本 run 的每个线程恰好出现一次，不可复制或静默丢弃 }
  * { 只有中心匹配提供的对应列可跨组合并；其他列独立保留，在另一组补 nil }
```

#### `StarThreadMatrix`：一组运行的星型线程矩阵

```viba
StarThreadMatrix =
    Object                                             { 一组运行的两两匹配与中心星型矩阵 }
  * $group_matches GroupRunPairMatches                 { 内部生成的组内匹配表；键是 run 下标对，值含距离与线程对应 }
  * $center_run_index data.RunIndex                    { 本组距离行和最小的 run 下标；平局取最小下标 }
  * $pairwise_distances list[list[float]]              { group_matches 派生的 N 乘 N 对称距离矩阵，对角为 0 }
  * $run_thread_ids list[list[(data.ThreadId | nil)]]  { N 行等长；列由中心线程或未匹配的非中心线程建立 }
  * { 矩阵行数等于 group_matches.run_count，center_run_index 在本组范围内 }
  * { 每个真实线程在本 run 行恰好出现一次；缺失位置为 nil，非线程 nsys 行不参与 }
```

RunPairIndices 使用 first_run、second_run 两个 RunIndex，明确指向组内运行列表，不是 ThreadId。RunPairThreadMatch.thread_pairs 才保存物理线程标识对。StarThreadMatrix 同时保存 group_matches、center_run_index 和线程矩阵，将“组内两两匹配—选中心—建立星型”的关系落实到字段。

#### `GroupRunPairMatches`：一组运行的匹配结果

```viba
GroupRunPairMatches =
    Object                                             { 公共函数内部产生的单组两两匹配数据 }
  * $run_count int                                     { 本组运行次数 N，至少为 2 }
  * $matches dict[RunPairIndices, RunPairThreadMatch]  { 键为组内 run 下标对；值是这两次运行的距离与线程匹配 }
  * { 键恰好覆盖 0 <= first_run < second_run < run_count，条目数为 N(N-1)/2 }
  * { 值的 thread_pairs 与 unmatched 分别对应键的 first_run 和 second_run }
```

#### `RunPairIndices`：组内运行下标对

```viba
RunPairIndices =
    Object                     { 一组内两个不同 run 的有序下标，构成一条无序匹配边的规范键 }
  * $first_run data.RunIndex   { 较小的组内 run 下标 }
  * $second_run data.RunIndex  { 较大的组内 run 下标 }
  * { first_run < second_run；两个下标在对应 GroupRunPairMatches 的范围内 }
```

#### `RunPairThreadMatch`：一次 run 对的匹配结果

```viba
RunPairThreadMatch =
    Object                                        { 两次运行的一对一匹配及其总体距离 }
  * $distance float                               { 0 到 1 的总体匹配距离，包括未匹配线程；双方均空为 0 }
  * $thread_pairs list[data.Pair[data.ThreadId]]  { first 属于第一 run，second 属于第二 run；各侧线程不重复 }
  * $unmatched_first list[data.ThreadId]          { 第一 run 未匹配的线程 }
  * $unmatched_second list[data.ThreadId]         { 第二 run 未匹配的线程 }
  * { 匹配线程与未匹配线程互斥，恰好覆盖各 run 的候选线程；不丢弃真实线程 }
```

#### 线程匹配、缺失计分与聚合顺序

每次 run 的候选线程取 callwatch 线程键与 nsys 线程行键的并集；仅真实线程行参与。对两 run 的线程构造成本矩阵：集合与次数方法用 FeaturewiseGini，序列方法用 StructuralDiff。使用匈牙利或 KM 完成最大基数、最小成本的一对一匹配；不设置额外相似度阈值。未匹配线程单独保留，匹配特征数据缺失是输入错误。每个无序 run 对只求解一次，反向复用同一关系，避免平局产生不一致。

真卡组与仿真组分别建立完全图：每个点是一条 run，任意两个不同点间先求一次线程匹配并保存匹配关系，边权是该两 run 的总体匹配距离。中心 run 取与本组所有点距离总和最小者，即距离矩阵行和最小者；平局取最小原始 run 下标。中心只用于线程对齐，不替代后续对全部真卡参考 run 的评分择优。

总体匹配距离定义为已匹配线程对的成本总和，加上未匹配线程数，再除以已匹配线程对数与未匹配线程数之和；双方均无线程时距离为 0。距离范围为 0 到 1，按无序 run 对构造对称矩阵，对角为 0。中心根据这些匹配距离选择，不能按矩阵只统计匹配成功的线程而遗漏未匹配线程。

组内矩阵以中心线程为列：中心与每个其他 run 直接匹配，沿中心对应关系填入该 run 的线程，没有对应则填 nil。非中心 run 中未匹配到任何中心线程的线程各自新增独立列，其他 run 在此列填 nil；不把这些线程静默删除，也不依靠非中心 run 之间的边推断它们属于同一列。所有行保持原 run 下标，最后补齐组内统一列数。

两个组内矩阵先独立确定，不因跨组评分改变中心或重做组内匹配。对两个中心 run 的线程按同一方法求匹配；每个实际中心线程对合并两侧对应的中心列。未匹配的中心列与中心行本来为 nil 的独立列不跨组推断对应，保留各自一列，在另一组所有行补 nil。保留每组原始行顺序，合并后真卡与仿真各 N 行均为 K 列。每个真实线程仍只出现一次；不通过拼接 run 的先后次序指定桥接对象。

内置匹配的最终列先按真卡中心线程标识排序，再排列仿真未合并中心列，最后按组别、原 run 下标及线程标识排列独立列。线程对平局使用固定 ThreadId 顺序。组内未出现在中心的线程不会因缺少中心对应而丢弃；它们在后续比较中按已有 nil 规则参与计分。

### `metric_evaluation.viba`

```viba
import execution_data as data
import thread_matching as matching
```

#### `EvaluateMetric`：匹配线程并计算一个指标

```viba
EvaluateMetric =
     MetricComputationOutcome
  <- $result data.MultiRun[data.AIInfraExecResult]  { 两组原始线程特征 }
  <- $metric_id data.MetricId                 { 当前指标标识 }
  <- $method MetricFunction              { 当前指标的特征来源、匹配、计算和边界规则 }
  <- {
       调用 method.thread_matcher 并校验 MatchedThreadMatrix；按实际 ThreadId 选择特征；
       组成 ComparableCase；nil 只来自矩阵，不来自特征选择失败；
       完整线程列调用 calc_metric，缺失列按 boundary 计分；先线程平均再在参考 run 间择优；
       成功返回 ok MetricComputation，不计算全指标总分；契约或计算失败返回 error str
     }
```

每个参考 run 先对上述线程列等权求平均，形成一个候选，然后在 N 个候选中择优。整组结果也是先逐线程计算再平均。不得逐线程选择不同参考 run 后再平均。保留线程矩阵及每个候选的逐线程值，才能解释匹配和择优结果。

#### `MetricComputationOutcome`：单指标成功或失败

```viba
MetricComputationOutcome =
    Oneof
  | $ok MetricComputation  { 单指标完整计算结果，不含全指标总分 }
  | $error str             { 匹配、特征来源、算法或边界规则失败；入口不得继续生成部分总分 }
```

#### `EvaluatorMethods`：外部指定的计算方法

```viba
EvaluatorMethods =
    Object                                         { 三项指标各自的完整配置 }
  * $callwatch_stack_distance MetricFunction       { 默认 CallwatchStackCounts、MatchThreadByStackSet、FeaturewiseGini }
  * $callwatch_call_order_distance MetricFunction  { 默认 CallwatchStackSeq、MatchThreadByStackSeq、StructuralDiff }
  * $nsys_structure_distance MetricFunction        { 默认 NsysTimeline、MatchThreadByNsysTimeline、StructuralDiff }
  * { 三项默认 boundary 为 distance：empty_value 为 0、unmatched_value 为 1；配置在运行前固定 }
```

每个 MetricFunction 同时指定 feature_selector、thread_matcher、calc_metric 和 boundary。前三项默认特征来源分别为 CallwatchStackCounts、CallwatchStackSeq、NsysTimeline；默认输出 distance，无线程值为 0，未匹配值为 1。标量算法只有在自定义 SelectThreadFeature 明确返回标量时可用，不假定 AIInfraExecResult 已含独立标量字段。

#### `MetricFunction`：线程匹配与线程级指标计算

匹配矩阵确定后，EvaluateMetric 按每个 run 的实际 ThreadId 调用 feature_selector，组成 ComparableCase；矩阵列编号不是物理 ThreadId。selector 只接受真实线程，来源缺失是错误；矩阵中的 nil 才表示无匹配线程。完整线程列调用 calc_metric，缺失列使用 boundary.unmatched_value，全部无线程使用 boundary.empty_value；所有结果须与 boundary 的 tag 一致。线程等权平均后才在参考 run 间择优。

```viba
MetricFunction =
    Object                                   { 一个指标的完整计算契约 }
  * $feature_selector ThreadFeatureSelector  { 从一次 run 的真实线程选择本指标特征 }
  * $thread_matcher matching.ThreadMatcher   { 固定线程匹配方法；nil 使用默认匹配器 }
  * $calc_metric CalcMetric                  { 对实际存在的同类线程特征计算指标 }
  * $boundary MetricBoundary                 { 预先固定输出 tag、无线程值及未匹配线程值 }
  * { 所有 calc_metric 返回值与 boundary.empty_value 使用同一 tag；线程平均后才在参考 run 间择优 }
```

#### `ThreadFeatureSelector`：明确线程特征的来源

```viba
ThreadFeatureSelector =
    Oneof
  | "CallwatchStackCounts"       { 读取 callwatch.thread_id2stack_sets[thread_id].stack_counts，包装 set_feature }
  | "CallwatchStackSeq"          { 读取同一线程的 stack_seq，包装 seq_feature }
  | "NsysTimeline"               { 读取 nsys 的 thread_id 行，包装 seq_feature；不读取非线程行 }
  | $custom SelectThreadFeature  { 自定义选择函数；可从现有字段计算标量，但不采集或读取文件 }
```

#### `SelectThreadFeature`：选择一个真实线程的特征

```viba
SelectThreadFeature =
     ComparableFeature
  <- $run data.AIInfraExecResult  { 一次运行已经准备好的特征 }
  <- $thread_id data.ThreadId     { 本次运行中真实存在的线程标识，不接受 nil }
  <- { 从 run 选择或计算一个特征；来源缺失是契约错误，不返回 nil，也不冒充真实空特征 }
```

#### `MetricBoundary`：指标的空输入与未匹配规则

```viba
MetricBoundary =
    Object                                { 在评估前固定，不通过伪造输入探测算法输出 tag }
  * $empty_value MetricValue              { 双方无线程或整组无线程时的结果，同时确定输出 tag }
  * $unmatched_value (MetricValue | nil)  { 至少一个真实线程存在但某个 run 缺失时的列值；nil 表示拒绝评估 }
  * { unmatched_value 非 nil 时须与 empty_value 同 tag、同单位并满足范围；完整列的算法结果也须同 tag }
  * { distance 的 empty_value 为 0、unmatched_value 为 1；similarity 分别为 1、0 }
  * { 无上界 tag 的 empty_value 必须预先指定；unmatched_value 可为 nil 表示拒绝缺失列，不得静默忽略 }
```

一侧线程缺失的两样本列使用 MetricBoundary.unmatched_value，计入平均分母；两侧均缺失的列为 nil，不计入分母。distance 与 similarity 的默认未匹配值分别为 1、0。无上界 tag 没有通用最差值：unmatched_value 为 nil 时，只要出现缺失列即返回 error；不静默忽略，也不临时探测或构造任意大数。

组内只计算本组至少一次存在的线程列；其中某次 run 缺失时使用 boundary.unmatched_value。整组不存在的列为 nil，不计入分母；全部无线程时使用 boundary.empty_value。参与指标特征来源缺失是错误，不属于上述 nil。附带标量均值仅在该组全部实际列完整时计算，否则为 nil；不以剔除不完整列后的均值冒充完整统计。

#### `CalcMetric`：内置指标算法名称或自定义函数

ScalarStddev 与 ScalarCV 仍是标量算法，但必须由 feature_selector 提供 int_feature 或 float_feature，且 boundary 预先给出空输入与缺失规则。ScalarMean 仅用于附带原始统计，不属于 CalcMetric，不参与择优或 Dot；两组原始均值保存在 MetricComputation，最终由 MetricEvaluation 继承。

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

序列联合折叠与结构特征提取使用 [rp_expr 仓库](https://github.com/lixinqi/rp_expr)中的 RpExprParser 与 get_unique_symbols_in_lets。当前核对版本为 [2433e6553d2d6133d18c15eb533736ce6dd0952d](https://github.com/lixinqi/rp_expr/blob/2433e6553d2d6133d18c15eb533736ce6dd0952d/rp_expr/get_unique_symbols_in_lets.py)；接口返回 list[dict[TokenId, int]]，每段序列对应一个计数字典。具体契约见 [get_unique_symbols_in_lets 说明](https://github.com/lixinqi/rp_expr/blob/main/get_unique_symbols_in_lets.md)。StructuralDiff 将各字典直接作为 MultiSetFeature.elem2counts，再调用 FeaturewiseGini。

StructuralDiff 将全部输入序列映射到统一 Primitive ID 字典，使用 RpExprParser 联合解析，window_size=8、fold_policy=default，使相同有序 motif 使用同一 TokenId。对联合表达式调用一次 get_unique_symbols_in_lets，返回按 body 顺序排列的计数字典，不跨序列合计。每个字典的键为对应 body 的非 root 可达 TokenId，值为该 TokenId 在该 body 递归展开树中的出现次数；排除所有序列 root，但其 children 仍参与计数。primitive 的次数对应原序列中的出现次数，symbol 的次数对应折叠表达式展开树中的出现次数，并非重新搜索 primitive pattern 的全部匹配次数。按原顺序将每个字典存入一个 MultiSetFeature.elem2counts，组成 SetFeature 列表并调用 gini。无需逐 body 重建表达式、另行提取集合或过滤次数键。空 body 对应空字典，单 primitive body 不被当作 root 删除；全部字典为空时复用 FeaturewiseGini 的返回 0 约定。两样本同时比较特征及次数；仅当共享特征次数一致时退化为集合对称差除以并集。

```viba
StructuralDiff =
     MetricValue
  <- $features list[SeqFeature[str | int]]  { N 段有序输入序列；N 至少为 2 }
  <- {
       统一 Primitive ID 字典并联合解析；
       调用一次 get_unique_symbols_in_lets，取得按输入顺序排列的非 root TokenId 计数字典；
       每个字典直接存入 MultiSetFeature.elem2counts，保持原顺序组成 SetFeature 列表；
       调用 gini 并返回其 MetricValue
     }
  <- $gini FeaturewiseGini                  { 内部依赖；转换完成后调用，固定绑定 FeaturewiseGini }
```

FlattenComparableCase 可用于同一输入情形内的统一标识与联合转换；计算指标前须按 indexes 恢复匹配列与 run 对应关系，不得把所有线程合并成一份运行特征。

#### `FeaturewiseGini`：集合特征的逐特征相对波动

设 N 为输入样本数，U 为全部 elem2counts 键集合的并集，c_i(x) 为第 i 个样本的 elem2counts 中特征 x 的次数，缺失记零。每个特征等权，不用总次数给不同特征加权。N=2 时，每个特征的贡献为两次出现次数的绝对差除以次数之和，再对特征并集等权平均。P=0 表示所有样本的集合与次数相同；P=1 表示每个特征仅存在于一个样本，各样本集合两两不相交。

```viba
FeaturewiseGini =
     MetricValue
  <- $features list[SetFeature[str | int]]  { N 个集合与逐特征次数映射；N 至少为 2 }
  <- {
       缺失特征次数记 0；每个特征求所有样本对的次数绝对差之和，除以 (N-1) 与该特征总次数的乘积；
       再对特征并集等权平均；返回 distance；全部集合为空时返回 0
     }
```

$$g_N(x)=\frac{\sum_{i<j}|c_i(x)-c_j(x)|}{(N-1)\sum_i c_i(x)},\qquad P=\frac{1}{|U|}\sum_{x\in U}g_N(x)$$

FlattenComparableCase 可用于同一输入情形内的统一标识与联合转换；计算指标前须按 indexes 恢复匹配列与 run 对应关系，不得把所有线程合并成一份运行特征。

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

$$\bar s=\frac1N\sum_i s_i,\qquad\sigma=\sqrt{\frac1N\sum_i(s_i-\bar s)^2},\qquad\mathrm{CV}=\frac{\sigma}{\bar s}$$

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
       按输入分支展平非 nil 元素；匹配后按列编号与原 run 顺序，匹配前按 Pair.first、Pair.second 顺序；indexes 保存输入位置对应的输出下标；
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

FlattenComparableCase 的 data 仅保存实际存在的元素，indexes 中的整数是对应元素在输出 data 中的下标。后续逐元素或联合转换须保持长度、次序，再按 indexes 恢复线程列、run 和 compared 的关联；nil 不占 data 元素。该结构只保存对应关系，不决定匹配或择优。

#### `ComparableCase`：各种可对比情形

```viba
ComparableCase[T] =
    Oneof
  | $thread_matched dict[int, ThreadwiseComparableCase[T]]  { 键为统一匹配列下标，对应 MatchedThreadMatrix 某一列；值保留该列各 run 的特征及缺失位置 }
  | $thread_unmatched ThreadwiseComparableCase[T]           { 匹配前的候选线程对；由 to_be_matched 三分支区分比较来源 }
```

三个 to_be_matched 分支只计算候选线程对距离：to_be_matched_gt 用于真卡组内边，to_be_matched_sim 用于仿真组内边，to_be_matched_gt_and_sim 用于两个中心之间的边。它们不表示匹配已经成功；线程匹配器基于全部候选距离完成指派，得到 thread_matched 分支使用的最终列。FlattenComparableCase 保留分支及输出下标关联，匹配前 Pair 顺序与匹配后矩阵索引不能混为一谈。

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

#### `MetricComputation`：单指标计算完成后的中间结果

```viba
MetricComputation =
    Object                                                 { 一个指标已完成的计算结果，不依赖其他指标或全指标总分 }
  * $metric_id data.MetricId                               { 本指标标识，与 metrics 的键一致 }
  * $ground_truth_value MetricValue                        { N 次真卡的整组计算结果 }
  * $simulated_value MetricValue                           { N 次仿真的整组计算结果 }
  * $comparison_runs list[MetricRunSample]                 { 第 i 项保存第 i 次仿真的候选与最优结果 }
  * $comparison_statistics MetricStatistics                { N 个最优 best_value 的均值、总体标准差与数量 }
  * $ground_truth_scalar_mean (float | nil)                { 各实际线程先按 N 次真卡求原始样本均值，再对完整线程列等权平均；非标量为 nil；不参与择优或 Dot }
  * $simulated_scalar_mean (float | nil)                   { 各实际线程先按 N 次仿真求原始样本均值，再对完整线程列等权平均；非标量为 nil；不参与择优或 Dot }
  * $matched_threads matching.MatchedThreadMatrix          { 本指标的两组星型、中心匹配与最终线程矩阵 }
  * $ground_truth_thread_values list[(MetricValue | nil)]  { K 列真卡组指标；整组均不存在的列为 nil，不参加该组平均 }
  * $simulated_thread_values list[(MetricValue | nil)]     { K 列仿真组指标；整组均不存在的列为 nil }
  * { comparison_runs 长度为 N；两组逐线程值长度等于 matched_threads 的 K 列；标量均值仅在全部实际列完整时可用 }
  * { 各指标值及候选值须与 method.boundary.empty_value 同 tag；候选索引保持原 run 顺序 }
```

#### `MetricRunSample`：一次运行样本中的指标结果

```viba
MetricRunSample =
    Object                                                    { 一次仿真对全部参考运行的候选与择优结果 }
  * $simulated_index data.RunIndex                            { 仿真运行索引，从 0 开始 }
  * $ground_truth_index data.RunIndex                         { 选中的真卡参考索引，从 0 开始 }
  * $candidates list[MetricValue]                             { N 个线程平均后的候选，顺序与 ground_truth 一致 }
  * $best_value MetricValue                                   { 先对每个参考的有效线程列求均值，再从 candidates 中择优；平局选最小参考索引 }

  * $candidate_thread_values list[list[(MetricValue | nil)]]  { N 个参考各有 K 个线程值；两侧均不存在的列为 nil }
  * { candidates 与 candidate_thread_values 均为 N 项；每项线程值为 K 列；两个索引均在 0 到 N-1 内 }
  * { best_value 等于 candidates[ground_truth_index]；每个 candidates 值先由对应线程列等权平均得到 }
```

#### `ThreadwiseComparableCase`：一个匹配列的可比数据

线程级位置的 nil 表示该 run 没有匹配到对应线程，区别于实际存在但特征为空的线程。ThreadwiseComparableCase 使用 T | nil 保存这些位置；FlattenedComparableCase.indexes 中对应位置同样保留 nil，非缺失整数始终是输出 data 的下标。

```viba
ThreadwiseComparableCase[T] =
    Oneof
  | $gt_and_sim GTAndSim[(T | nil)]         { 一次仿真与全部真卡；nil 表示该 run 未匹配到此列线程 }
  | $ground_truths list[(T | nil)]          { 按原运行顺序排列的真卡组线程特征 }
  | $simulated list[(T | nil)]              { 按原运行顺序排列的仿真组线程特征 }
  | $to_be_matched_gt data.Pair[T]          { 真卡组内两 run 的候选线程对，用于两两匹配与选中心 }
  | $to_be_matched_sim data.Pair[T]         { 仿真组内两 run 的候选线程对，用于两两匹配与选中心 }
  | $to_be_matched_gt_and_sim data.Pair[T]  { 两个星型中心的候选线程对，用于合并矩阵 }
```

#### `GTAndSim`：一次仿真与参考运行池

```viba
GTAndSim[T] =
    Object                 { 一次仿真线程特征与全部真卡参考线程特征 }
  * $ground_truth list[T]  { N 个参考，保持原真卡运行顺序 }
  * $compared T            { 当前仿真运行的对应线程特征 }
```

#### `SummarizeMetricValues`：原始尺度上的均值与标准差

```viba
SummarizeMetricValues =
     MetricStatistics
  <- $values list[MetricValue]  { 非空、同 tag、同单位的有限样本 }
  <- { 原始数值计算算术均值与总体标准差；均值保留原 tag；标准差不附大小好坏语义 }
```

#### `MetricStatistics`：统计结果

```viba
MetricStatistics =
    Object             { 同一指标原始尺度的样本统计 }
  * $mean MetricValue  { 算术均值，保持原指标的 tag 与单位 }
  * $stddev float      { 有限且非负的总体标准差，与原指标同单位 }
  * $count int         { 有效样本数；必须等于预期 N，线程平均后的 run 值；不能静默跳过失败 }
```

#### `MetricValue`：范围与大小好坏语义

```viba
MetricValue =
    Oneof
  | $distance float           { 0到1 之间，0 表示完全一样，1 表示完全不一样 }
  | $similarity float         { 0 到 1 之间，0 表示完全不一样，1 表示完全一样 }
  | $bigger_is_better float   { 大于等于 0，不限于 0 到 1 之间。 }
  | $smaller_is_better float  { 大于等于 0，不限于 0 到 1 之间。 }
```

### `evaluation_report.viba`

```viba
import execution_data as data
import metric_evaluation as metrics
```

#### `BuildEvaluationReport`：全部指标就绪后聚合总分

```viba
BuildEvaluationReport =
     EvaluationOutcome
  <- $spec data.EvaluatorSpec                            { 固定指标顺序与权重 }
  <- $metrics dict[data.MetricId, metrics.MetricComputation]      { 全部参与指标的完整计算结果，不含总分 }
  <- {
       校验键集、metric_id、N、各指标 tag 及每个候选的参考索引；
       分别对两组整体值、同一仿真下标的各指标 best_value 执行 dot；
       任意 DotOutcome.error 原样转为 EvaluationOutcome.error；
       全部成功后将每个 MetricComputation 与相同的三个总分字段组合为 MetricEvaluation；
       返回完整 EvaluationReport，不先用零值填充再修改总分
     }
  <- $dot WeightedMetricSum  { 内部依赖；绑定 evaluation_report.viba 的 Dot，保留明确失败分支 }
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
    Object                                          { 按 M 个指标保存结果；运行维度仅用于 N 个仿真对比结果 }
  * $spec data.EvaluatorSpec                        { 固定的指标顺序与权重 }
  * $metrics dict[data.MetricId, MetricEvaluation]  { 键集等于 spec.metric_ids }
  * { metrics 的键数等于 M；每个指标的 comparison_runs 长度为 N }
```

metrics 按 MetricId 保存 M 个最终 MetricEvaluation。EvaluateMetric 先返回 MetricComputation，保留两组整体值、逐线程值、matched_threads、N 个 comparison_runs 及其统计；此时没有总分字段。BuildEvaluationReport 收齐全部 MetricComputation 后，按同一仿真下标跨指标执行 Dot，全部成功才组合三个全指标总分字段。不同指标仍可选择不同真卡参考；candidates 与 best_value 均为线程平均后的 run 值。

#### `MetricEvaluation`：一个指标的全部计算结果

```viba
MetricEvaluation =
    metrics.MetricComputation                   { 单指标结果与全指标聚合结果的最终组合 }
  * $ground_truth_total_score DotResult         { 全部参与指标的真卡组整体值点积 }
  * $simulated_total_score DotResult            { 全部参与指标的仿真组整体值点积 }
  * $comparison_total_scores TotalScoreSamples  { 同一仿真下标跨指标 best_value 的点积及统计 }
  * { 三个字段只在全部指标计算及 Dot 成功后填写；各 MetricEvaluation 携带相同的全指标聚合结果 }
```

#### `TotalScoreSamples`：N 次比较的全指标总评分

先保存三项指标的逐线程结果和线程平均后的两组结果、N 个仿真最优结果，再按指标顺序与固定权重执行 Dot。candidates 是每个参考 run 的线程平均值，best_value 从这些 run 候选中择优，comparison_total_scores[i] 聚合对应 simulated[i] 的各指标 best_value。附带原始标量统计不参与这三个默认 distance 总分。

```viba
TotalScoreSamples =
    Object                   { N 个仿真最优值的全指标点积及统计 }
  * $values list[DotResult]  { 第 i 项为各指标 comparison_runs[i].best_value 保留 tag，校验同 tag 后按归一化权重点积 }
  * $mean float              { values 的算术均值 }
  * $stddev float            { values 的总体标准差 }
  * { values 长度为 N；所有数值有限；stddev 非负 }
```

#### `Dot`：明确数值输入输出

Dot 实现 WeightedMetricSum：合法输入返回 DotOutcome.ok，非法 tag、权重、数值范围或非有限结果返回 DotOutcome.error。BuildEvaluationReport 先解包成功分支，再填写 DotResult；失败直接转为 EvaluationOutcome.error，不写入部分总分。

```viba
Dot =
    WeightedMetricSum { 同一加权指标接口的内部实现；成功返回 DotOutcome.ok，失败返回 DotOutcome.error }
```

#### `WeightedMetricSum`：保留失败分支的加权指标接口

```viba
WeightedMetricSum =
     DotOutcome
  <- $values list[metrics.MetricValue]  { 非空、同 tag、有限且满足分支范围 }
  <- $weights list[float]       { 与 values 等长，有限非负且和大于 0 }
  <- { 归一化权重后求内积；非法输入或非有限结果返回 error，不返回裸浮点失败占位值 }
```

#### `DotOutcome`：点积成功或失败

```viba
DotOutcome =
    Oneof
  | $ok DotResult  { 已完成合法性校验的有限点积结果 }
  | $error str     { tag、权重、数值范围或结果有限性不满足要求 }
```

#### `DotResult`：点积的数值结果

```viba
DotResult =
    float { 有限加权结果；范围和方向由参与聚合的统一 MetricValue tag 决定；仅 distance 与 similarity 限定为 0 到 1 }
```

1. 真卡与仿真各运行 N 次；组内指标直接处理整组特征，不构造按相邻真卡差异定义的基线样本。
2. gt_and_sim 对全部参考逐一计算候选，再按 tag 择优：distance 与 smaller_is_better 取最小值，similarity 与 bigger_is_better 取最大值；相等取最小参考索引。任一必需候选失败则整体失败。
3. 全部已准备输入、两组星型匹配及中心合并结果与计算值必须有效；运行时校验与确定性测试负责数据和数值约束。

## 附录：Viba 描述约定

Viba 描述类型与函数接口。Object 表示积类型，Oneof 表示和类型；字段与参数使用 tag，花括号保存语义说明。

Viba 仓库：[https://github.com/lixinqi/viba](https://github.com/lixinqi/viba)。本次校验版本：`224aab45967d29b88e9dc6586b21274b11491ea1`。
