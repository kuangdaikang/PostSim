# PostSim 成本数据库

[cost_database.json](cost_database.json) 是训练、生成、视觉和世界模型共用的成本入口。参考硬件统一标为 **NVIDIA H200 NVL**；目标模型和硬件通过实际算子形状、计算量、访存量及硬件能力进行缩放。不同 kernel、dtype 和局部形状分别查询，不按角色复制成本，也不使用整角色或整个世界模型的实测耗时预测。

**本轮算子成本库建设已完成并正式启用。** 整程、多指标和跨硬件精度验证是独立工作，真机数据与索引见[真机数据库](../../.artifacts/experiments/native_data/README.md)。

## 正式数据与用途

| 分区 | 数据与用途 |
|---|---|
| [operators](operators/h200_nvl) | 原有训练/生成算子继续复用，新增 333797 个拟合键；包含 PPO、MoE、视觉编码/merger/特征处理、iVideoGPT 编解码及自回归计算所需的算子实现 |
| [generation](generation/h200_nvl/sampler.json) | 2324 个 sampler 拟合形状；保留已确认的原生 sampler 聚合计费边界 |
| [communication](communication/h200_nvl) | collective 观测和参考拓扑，仅用于后端参数核对及精度验证，不查询消息耗时作为节点成本 |
| [transfer](transfer/h200_nvl) | 纯 H2D/D2H 拷贝记录，用于核对参数；运行时按字节、路径和资源竞争计算 |
| [control](control/presets.json) | 既定的事务级通用预设，同一事务跨硬件/模型复用，按真实依赖位置计费 |
| [hardware](hardware) | 成本缩放的参考硬件规格；目标服务器拓扑和链路参数由任务硬件配置提供 |

统一入口共有 **351088 个有效运行时成本键**。其中包含原有 15002 键、新增 333797 个普通算子拟合键及 2289 个 sampler 拟合键。训练 FA2、生成 FA3、融合和未融合实现保持独立；模型名仅用于恢复测量形状，不参与查询。

## 统一缩放

所有计算成本共用 `CostDatabase → PortableOperatorCosts`：按实际实现、精度和局部形状选择实测点，再按计算规模、实际字节量及目标硬件能力缩放。基准硬件的精确命中直接返回实测值；其余情况用邻近实测点估计。主要公式为：

```text
R = max(计算量 / 对应精度算力, 访存量 / 显存带宽)
T ≈ 实际调用次数 × 固定设备开销 + ρ × R目标 × e参考/e目标
```

对一个普通算子参考点，这也可直接写成 `T目标≈t₀+(T参考实测−t₀)×R目标/R参考×e参考/e目标`。因此 `ρ` 只是实测成本归一化后的中间量，并非额外猜测的效率；多个邻近参考点时，对各点缩放结果加权。规模改变实际计算量/访存量，精度改变实际字节及相应运算路径的算力，硬件改变目标算力和带宽；固定设备开销不随理论服务量同比缩放。

单算子的调用次数为1；多张量转换/累加使用实际内核调用数。固定项优先由同实现、精度、后续形状维度及packed序列条数相同的源数据多尺寸扫描按相对残差拟合，防止大尺寸绝对时间淹没短算子固定平台；没有可辨识扫描的结构保留原family近似。查询按形状及参考服务量选择最多两个锚点，分别分离各自固定项，再将实测剩余成本按`R目标/R参考×e参考/e目标`缩放并加权；不会把全family的拟合总时间代替已有实测。固定项最多等于该锚点总时间，多调用固定项随实际调用次数变化。`ρ`只是源实测余量的归一化系数；目标GPU统一效率另由硬件输入提供，不从整程误差反推。该分解是源数据近似；固定项被上界截断、余量为0时，不代表真实硬件完全不存在吞吐成本。

基准硬件、相同形状精确命中时直接使用实测值。无法分离固定项时，显式采用总成本的 roofline 与硬件效率比近似，不猜固定项。模型改变重新计算形状、工作量及调用次数；硬件改变替换相应算力和带宽，通过硬件输入中的单一 `execution_efficiency` 修正相对执行效率。每种GPU共用一个正数，H200归一化为1；它是相对倍率，可以大于1，不是利用率百分比。未指定时默认1，表示尚无额外效率修正。实现和形状的实测余量仍由锚点保留，不按算子族另设目标效率。

FA2使用`bf16_tensor_mma_sync`路径；明确`compute_capability=9.0`的Hopper默认采用通用BF16峰值的2/3，依据NVIDIA GTC 2025作者报告第4页。硬件`compute_flops_per_s`显式指定该路径时优先使用；其他或未知设备缺省沿用通用BF16上限。FA3/WGMMA、普通GEMM不使用这一限制。原始成本表的`work`字段保留采集时信息，运行时按当前算子实现重算工作路径，不改写原始测量。

## 局部验证与硬件效率检查

新增普通算子 **19656 个 dev、39182 个 holdout** 位于 [supplement](operators/h200_nvl/supplement)，分别与 fit 按 kernel/dtype/shape/sequence_lengths 完整键隔离。sampler 另有 **135 个 dev、268 个 holdout**；原有 1313 个留出点继续保留，不参与运行时查询或缩放拟合。

2026-11-09数据验收通过并正式入库，本轮按新统计口径重新CPU检查：每点取绝对百分比误差，同一算子实现与dtype内等权求平均，再取各类平均误差的中位数，不按耗时加权。H200独立holdout共 **40763点、131类**，预测无缺失，代表误差 **1.326%**；dev为 **1.361%**。逐类数据与说明见[验收结论](acceptance.md)和[RTX算子参数检查](../../.artifacts/experiments/dac2027/accuracy/cross_hardware/operators.md)。原始测量与采集环境保存在`.artifacts/cost_collection`，未实测超容量角点不计覆盖。

RTX 3080 Ti的统一相对效率为 **1.707603**（H200=1），由全部1281点的预测/实测总设备时间倍率等权算术平均确定。再在同组检查，129个实现/精度类的平均绝对百分比误差中位数为 **29.603%**；替换原60点数据。三类FA3因目标架构不支持而未计覆盖，其他原生实现的采集详情见[算子报告](../../.artifacts/experiments/dac2027/accuracy/cross_hardware/operators.md)。目标成本不入参考库，其他实验未重跑。

## 参数来源与审查边界

**带宽、容量、拓扑及通信延迟等目标硬件信息属于仿真输入，不能藏在通用事务预设中。** 通信/搬运观测用于核对硬件或后端配置，不作为框架内部的逐消息补差表。

| 参数类别 | 来源与处理 |
|---|---|
| GPU算力、统一执行效率、HBM带宽/容量，CPU容量/内存带宽 | `configs/hardware/*.json`；成本库中的hardware只描述参考设备 |
| GPU链路带宽/传播延迟、PCIe路径与共享容量 | 硬件配置的 `interconnect` / `transfer_resources`，由原生通信及搬运模型消费 |
| 生成collective有效参数及endpoint | 按既定约定保存在LLMServingSim的目标设备 `hardware.yaml`；H200两卡AR/AG系数仅在组及物理边匹配时生效；未指定的字段允许沿用公开的后端默认 |
| SimCCL算法选项、ns-3协议参数及FlowSim选择 | 硬件的后端配置；通用Ring步骤等为算法规则，不另建逐负载延迟表 |
| 架构、dtype、并行度、batch、长度、KV预算、冻结和规划次数 | 任务描述及verl派生信息，不是内部校准项 |
| GPU固定项与局部 `ρ` | 算子fit数据自动计算；属于成本缩放，不是CPU管理事务预设 |
| 通用事务延迟 | `control/presets.json` 的24项；同事务跨硬件/模型共用，允许有依据地校准 |
| 缺测实现的工程效率/启动项 | 仅显式 `estimated` 入口启用，默认0.35计算效率、0.5访存效率、2 μs启动；正式库不默认使用 |

ASTRA的 `local-mem-bw` 由目标GPU的 `npu_mem.mem_bw` 覆盖，保留小数带宽；H200为4800 GB/s。endpoint继承目标设备的LLMServingSim `hardware.yaml`：本地`NVIDIA H200 NVL`保留1.3 μs，PostSim的`NVIDIA H200`和RTX 3080 Ti按最新要求使用2.5 μs；阶段组合baseline独立使用10 μs。其他设备未指定时允许沿用上游10 ns。reference搬运共用各自硬件输入中的主机内存路径；新W输入按已核实的DDR5规格使用281.6 GB/s/socket理论上限。已固定结果保留各自保存的输入，这些带宽均不是框架内部主机事务常量。 本地Ring/Fast路径也读取同一个endpoint值，不再写死10 ns；修正记录见[后端修改](../related_work_code/LOCAL_MODIFICATIONS.md)。

## 计费边界与控制预设

- 正式仿真仅指定硬件与任务描述；环境默认定位本目录的 `cost_database.json`。GPU 计算读取局部算子/保留的 sampler 成本，主要存储由结构和依赖计算。
- 训练执行与通信使用 SimAI/FlowSim，ns-3 保留为通信精度对照。生成计算/调度复用 LLMServingSim；通信参数在该后端 `hardware.yaml` 中生效。
- 计算测量不包含通信、主机搬运、CPU 提交或依赖等待；这些由对应模型分别计费。通信、transfer 子库不作为附加运行时查表延迟。
- CUDA Graph 按实际 padding/请求尺寸使用参考算子成本，不额外乘统一加速系数。优化库与内核实现的差异仍需独立精度验证。
- [estimated](estimated/README.md) 是显式估算入口，继续引用正式测量库；仅在已声明缺失实现时提供结构化估计，不把估算标成实测，也不自动扩大正式支持范围。

控制文件保存 **24项通用事务预设**，不是按硬件/模型查整角色耗时的实测表。同一事务跨模型和硬件共用数值，不同事务可以不同；完整数值见 [presets.json](control/presets.json)。

2026-11-15按用户要求采用`prior_transactions_v5`，恢复此前提高前的15项工程预设：普通/反向提交100 μs，参数/reference/梯度准备分别为0.8/1/1.5 ms，首次优化器状态与工作区准备180/200 ms；前向输入/结果整理50/30 ms，更新输入/结果整理100/5 ms；发布逐参数提交35 μs，分桶/IPC/收尾8 ms/200 μs/5 ms。旧值与已保存的正式配置一致，不从当前角色或整轮误差反推。生成、sleep/wake、缓存交还、规则评分与优势整理8项沿用原值；预设不新增事件种类，也不改变依赖和执行粒度。

当前版本为`prior_transactions_v7_cache_release_100ms`：沿用通用普通内核提交15 μs，依据已有独立ready-input CPU调用微基准；世界模型使用该入口，不再逐算子重复收取FSDP模块准备100 μs。已知RMSNorm与逐张量转换按实际实现入口数计提交，GPU服务仍只计一次，view只保留零服务的状态依赖。训练100 μs包含主要操作的普通组织与提交，不等于裸内核启动；生成35 μs按实际提交单元计费，完整CUDA Graph内共用一次，图外任务及eager节点分别计费，每batch另有100 μs准备。两者保留通用工程预设，不依据角色残差调参，也不宣称已精确测得这两个数值。缓存交还`actor_cache_release`由700 ms改为通用100 ms：独立ready-GPU清理256 MiB–3 GiB缓存约需3.5–56 ms，取带余量的工程预设，不按模型大小或整轮残差拟合，不改变原依赖位置。其余事务数值不变；本轮仅T01–T03重跑，已固定实验保持不动。

| 参数组 | 插入位置与计费边界 |
|---|---|
| `kernel_submit` | 普通内核实现的主机提交，当前用于世界模型，按已知实际入口数计费；不含GPU服务 |
| `preparation.operator_submit/autograd_submit` | 每个主要前向、本地操作、反向或重算入口的组织/提交，100 μs；不是裸内核启动，不重复包含另计的FSDP hook |
| `parameter_prepare/reference_copy_prepare/gradient_pack_prepare` | 参数、reference搬运及梯度打包的准备；实际传输、转换、打包另计 |
| `optimizer_state_prepare/optimizer_workspace_prepare` | 首次状态创建和优化器工作区准备；不含初始化/Adam内核及等待 |
| `role_io.*` | 前向/更新的输入组织和结果收集，按对应调用边界执行 |
| `generation.batch_prepare/submit` | 每batch准备100 μs；每实际提交单元35 μs，按Graph捕获边界共享，图外及eager节点单独计费；保留lookahead重叠 |
| `management.sleep/actor_cache_release/wake_weights/wake_kv` | 对应休眠、交还和唤醒事务；数据就绪等待由依赖产生 |
| `management.publication_*` | 发布分桶、IPC分发、逐参数提交及收尾，不替代整段发布 |
| `rule_score/advantage` | 规则评分20 ms、通用优势整理100 ms；PPO GAE/returns另按CPU工作量估计 |

通信、拷贝的整调用观测不能校准这些主机服务。只在能分离独立服务且有明确依据时调整预设，不按整程残差补常数。已采参数核对数据与结论见[参数检查](../../.artifacts/cost_collection/parameter_review.md)。

## 采集记录与后续补充

本轮133组、395327个新增成本键已完整回传；正式库只接收fit，dev/holdout继续独立。公共算子覆盖稠密/PPO/MoE及视觉、视频内部计算；sampler覆盖原生vLLM V2的既定采样契约（temperature=0.7、top-k=20、top-p=0.8）。完整形状范围见[清单覆盖](../../.artifacts/cost_collection/plans/full_scale/coverage.md)，不把超过单卡容量的未测形状计入覆盖。

原始计算记录位于 `.artifacts/cost_collection/runs/full_scale/gpu1_h200/`，本地通信/搬运依据位于 `runs/full_scale/local_h200_nvl_gpu0_1/`。工具与命令见[采集说明](../../.artifacts/cost_collection/README.md)，属于独立实验工具，不纳入PostSim运行依赖。远程结果、日志与临时目录已在完整回传后清理，多指标仍需复用的环境保留。

后续扩库继续按实现、dtype、实际局部形状和序列组成去重，不能把重复计时计为新点。预热和预分配在计时外完成，保留至少3组独立观测；进程/显存查询放在组间，不在计时期间高频监测。fit/dev/holdout分开保存，原始数据不改写；通信、搬运和完整组件观测不转成运行时耗时表。

算子缩放精度结果已由用户确认固定：H200独立留出为1.326%，RTX 3080 Ti扩展测点为29.603%；未经明确要求不重新计算或替换。固定范围见[实验策略](../../.artifacts/experiments/dac2027/result_policy.json)。
