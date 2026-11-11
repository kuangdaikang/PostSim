# Baseline 仿真与精度对比约定

后续对照沿用本文的两种仿真方式。配置、样本与基础成本可以更新，输入合成方式和工具的建模边界保持一致；需要改变这些边界时先讨论。当前结果见[总报告](../../.artifacts/experiments/baselines/comparison.md)，上游提交见[VENDORED_SOURCES.md](VENDORED_SOURCES.md)。RLinf已退出baseline，其废弃驱动及实验输出已删除，参考源码仍本地忽略；Frontier与Charon不纳入后训练baseline。

## 1. 共同标准

允许用正式算子库、独立通信数据和目标硬件/模型配置，合成工具原本接受的性能输入；允许配置、接口适配及已有功能的实现缺陷修复。**不移植PostSim的调度、状态、CPU/VMM预设，不用PostSim预测或真机整角色耗时补差额，不外加工具未覆盖的后训练阶段。**

当前算子来源为[正式统一库](../profiles/cost_database.json)。已有`current_simulation/config.json`仅提供规范化硬件、任务、分批及样本输入，不读取其中目录下的预测结果作为baseline成本。真机耗时只在预测完成后用于误差计算。

## 2. 两种仿真方式

### ReaL：目标配置的有效层输入＋原生调用级估计

入口：[baseline_real.py](../../.artifacts/validation_tools/baseline_real.py)。调用原生层/RPC时间公式、参数重分片planner和C++调用调度器，不运行PostSim执行图。

- **训练输入：** 按实际微批合成embedding、decoder、head成本；把参数转换/打包、FSDP参数聚合、梯度同步/累加与分片优化器计入对应层。root工作折入head，每个minibatch只计一次优化器；decoder重计算计入反向输入，关闭原估计器额外的整前向项，避免重复计算。
- **通信与搬运：** 层内采用串行近似。环式AllGather使用本地参数分片字节，ReduceScatter使用完整梯度字节；reference按每微批的FP32参数分片计H2D，共享PCIe汇总所有rank的传输量。带宽、路径和延迟来自目标硬件。成本按完整rank汇总后取较慢者，不逐层拼接不同rank。
- **生成输入：** 保留原生固定批次近似，使用平均prompt长度、最大输出长度，prefill加重复首个decode成本；当前层内TP AllReduce使用独立H200测量插值。更换硬件时须匹配通信输入，不能照搬H200耗时。
- **重分片与容量：** 原生planner读取目标同机带宽，保留原每段30 ms及跨机公式；静态容量按实际参数/梯度/优化器分片与共享模型去重，保留原临时内存启发式。依次应用[同步](realhf_sync_fix.patch)、[容量](realhf_capacity_fix.patch)、[带宽接口](realhf_bandwidth_fix.patch)补丁。

仍不表达FSDP预取重叠、CPU服务和完整切换流程；原重分片采用DP/TP布局，不能视为真实FSDP发布路径。当前不支持actor参数/优化器卸载及延迟梯度同步。详细输入保存在`real/layer_inputs.json`，容量通过不等于峰值精度已验证。

### SimAI＋LLMServingSim：纯训练与推理的独立阶段组合

入口：[compare_stage_combination.py](../../.artifacts/validation_tools/compare_stage_combination.py)。使用独立`simai_baseline/`与`llmservingsim_baseline/`源码，区别于PostSim带本地扩展的运行时后端。

- **训练：官方SimAI Analytical。** 算子库提供纯GPU计算，目标配置提供通信量，映射到原生fp/ig槽；FSDP组借用TP communicator，计算量不再除以TP。保留原生前向/逆序反向、阻塞通信及`cal_busbw`/消息效率表，使用`_EndToEnd.csv`中的计算＋通信时间，不读取compute-only事件时钟。
- 当前原生overlap参数为tp/dp/ep=0、pp=1；`-nv`按GiB/s传入，例如90 GB/s对应83.819 GiB/s。上游效率表按最大消息归一化，仅保留尺寸衰减。本对照不用FlowSim或ns-3，也不加入FSDP预取调度。
- **生成：原版LLMServingSim scheduler＋ASTRA/Chakra。** 正式库转换成原生CSV，sampler合入`per_sequence.csv`；按目标轮次prompt/output长度构造请求。保留原生插值、CUDA Graph padding、KV管理和通信；参数来自对应`hardware.yaml`，endpoint同步写入实际`system.json`，当前为1300 ns。
- **总时长只相加生成、old-logprob、reference的GPU前向及actor更新。** 不加入reference CPU搬运、休眠、发布、规则奖励/优势控制、主机准备或跨阶段状态成本。

### 完整后训练资源指标的比较范围

资源实验比较完整后训练。ReaL使用原生显存峰值估计；纯SimAI＋LLMServingSim缺少状态切换、发布及跨阶段搬运，不参与整程通信规模与耗时对照，阶段内部通信统计不替代整程结果。

组合显存按同一设备口径取`max(M_SimAI, M_LLMServingSim)`，前提是两工具各自输出显存峰值。当前采用的SimAI Analytical没有这一输出：原生[报告接口](simai_baseline/astra-sim-alibabacloud/astra-sim/workload/Workload.cc)和[CSV汇总](simai_baseline/astra-sim-alibabacloud/astra-sim/workload/Layer.cc)输出计算/通信时间等统计，不包含训练显存峰值。因此当前组合显存记为“不支持”，不单独使用LLMServingSim生成侧内存/KV参加资源对照，也不外加容量估算器。

请求级时间仍按时间实验的原定口径比较，本节仅约定资源实验的参与范围。

## 3. 后续实验流程与统计

1. 确定硬件、模型、并行/微批、样本输入、正式库版本和上述上游版本。ReaL与独立组合按目标轮次输入预测。
2. 为新一轮实验使用新的输出目录；库或配置变化后重新生成层/CSV输入，避免沿用旧预测缓存。保留两个baseline的`results.json`、必要的成本输入及运行配置。
3. 只核对必要条件：配置与单位一致、collective字节和优化器次数正确、角色与总时长闭合、预测轮次与真机`run_id/step`匹配。缺失阶段按覆盖范围报告，不补成真机耗时。
4. 对同一完整后训练窗口计算`(预测−真机)/真机`，负数为低估；保留逐轮结果，主统计排除每次运行首轮。分别列出各配置最小绝对误差轮次、同一轮次对照及全部暖轮MAPE，不把最小值写成平均值。总差额包含输入近似、工具覆盖缺口与模型误差，不能全部归于原工具。

当前驱动验证的是双卡H200 NVL、Qwen3-8B、同步GRPO、reference/KL、FSDP2/TP2，三配置共54轮（45个暖轮）。部分硬件/布局、输入路径及汇总轮数仍按此实验设置；新模型或卡数需要核对并适配这些输入接口，不能仅换文件名就认为已支持。方法约定保持不变，跨硬件/模型能力也不由本次结果自动证明。

## 4. 当前实验复现入口

在`postsim`目录运行，均为CPU仿真，无需GPU；以下默认输出到当前`baselines/`目录，新实验应另设`--output`并更新输入索引。独立组合的索引目前位于驱动内，汇总器也仍限定当前三配置/54轮，新增实验时只调整这些实验入口。

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
../.venvs/verl_probe/bin/python ../.artifacts/validation_tools/baseline_real.py

CUDA_VISIBLE_DEVICES='' PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
../.venvs/llmservingsim/bin/python ../.artifacts/validation_tools/compare_stage_combination.py

python ../.artifacts/validation_tools/summarize_baselines.py
```

上游构建与各方法具体输入见总报告链接的两份方法说明。汇总脚本仅整理已有预测与真机记录；它不重新仿真或校准。后续修复上游缺陷仍记录在[LOCAL_MODIFICATIONS.md](LOCAL_MODIFICATIONS.md)，不因更换实验而悄悄改变上述输入范围。
