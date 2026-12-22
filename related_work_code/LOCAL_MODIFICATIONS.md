# PostSim 对上游源码的改动

本文按组件说明 PostSim 对执行接口、调度和资源管理的修改。各组件的上游版本及许可见[第三方源码与版本](VENDORED_SOURCES.md)，构建步骤见[后端说明](README.md#构建后端)。

## SimAI、SimCCL 与 FlowSim

SimAI 保留原有训练入口，另通过 [PostSimDag](simai/astra-sim-alibabacloud/astra-sim/workload/PostSimDag.cc) 接收 PostSim 展开的算子图。计算、主机提交、数据搬运和集合通信分别占用相应资源。节点按依赖就绪，跨任务的数据和显存状态由[执行事件](simai/astra-sim-alibabacloud/astra-sim/workload/PostSimEvents.hh)传回 PostSim。

| 模块 | 改动 |
|---|---|
| [工作负载执行](simai/astra-sim-alibabacloud/astra-sim/workload/) | 解析 `POSTSIM_DAG_V4`，按 rank 分发节点并共享通信组表。使用 64 位时钟记录延迟，支持零耗时状态节点和节点开始、完成、rank 完成通知。 |
| [SimCCL 通信组](simai/SimCCL/src/mock/v2.30/MockNcclGroup.cc) | 按实际 TP、DP、EP 和专家数据并行组生成通信流。按消息大小和协议选择环形通信通道，分配余数字节，并按组回收已消费的流图。 |
| [集合通信](simai/astra-sim-alibabacloud/astra-sim/system/collective/NcclFlowModel.cc) | AllToAll 支持逐对端字节量和仅接收的 rank。小于组内设备数的 AllReduce 消息按原始载荷执行归约和广播，避免分块后消息长度为零。 |
| [网络前端](simai/astra-sim-alibabacloud/astra-sim/network_frontend/ns3/) | 修正延迟单位转换、直连路由和无 NVSwitch 时的通道初始化。包级路径修正极小消息的完成通知及多包流的完成时机。 |

默认网络后端为 FlowSim。[构建配置](simai/astra-sim-alibabacloud/astra-sim/network_frontend/ns3/PostSimFlowSim.cmake)直接编译[流级核心](simai/astra-sim-alibabacloud/astra-sim/network_frontend/flowsim/)，由 [FlowSim.cc](simai/astra-sim-alibabacloud/astra-sim/network_frontend/ns3/FlowSim.cc) 对接原生时钟、路由和 SimCCL 回调。流到达或完成时先结算已传输字节，再按最大最小公平原则重新分配带宽。同一时刻完成的流先释放链路再触发回调。每个拓扑只调度最近一次完成事件。

[主机传输模块](simai/astra-sim-alibabacloud/astra-sim/workload/PostSimHostTransfers.hh)按资源路径分配 CPU 与 GPU 之间的共享带宽。SimAI 与生成侧 ASTRA 各自通过事件时钟调用这一实现，搬运期间不占用 GPU 计算槽。

## LLMServingSim、ASTRA 与 Chakra

[生成调度器](llmservingsim/serving/core/scheduler.py)根据请求状态和 KV 容量形成批次。[执行图生成器](llmservingsim/serving/core/trace_generator.py)接入外部模型结构和算子成本接口，按当前批次展开计算与通信。生成的任务可直接交给 [Chakra 转换器](llmservingsim/astra-sim/extern/graph_frontend/chakra/src/converter/llm_converter.py)，通过通信组名指定参与设备。

| 场景 | 改动 |
|---|---|
| MoE | [专家执行模块](llmservingsim/serving/core/moe_execution.py)按 TP、DP、EP 布局展开路由、专家计算和合并。均匀专家负载下仍计入本地 token 数、填充及不等长集合通信。 |
| 预填充与解码分离 | 预填充端生成首个 token 后保留源 KV，解码端先预留空间，再通过 [ASTRA 传输接口](llmservingsim/astra-sim/astra-sim/network_frontend/analytical/congestion_unaware/main.cc)收取分片。传输完成后释放源页并允许解码。 |
| 视觉与规划 | Qwen3-VL 首次使用媒体时展开视觉编码和 DeepStack 任务。解码端重算所需的媒体可单独上传和转换。iVideoGPT 的自回归部分由生成侧展开，完整预测图交给 SimAI 执行。 |
| 奖励模型 | `classify` 路径执行预填充、末 token 池化、类型转换和标量头，不进入逐 token 解码与采样。 |

[配置构建器](llmservingsim/serving/core/config_builder.py)传入设备映射、物理链路和目标 HBM 带宽。[物理网络模型](llmservingsim/astra-sim/astra-sim/network_frontend/analytical/congestion_unaware/PhysicalNetwork.cc)按路径瓶颈带宽及传播延迟计算通信时间，[MemBus](llmservingsim/astra-sim/astra-sim/system/MemBus.cc)读取端点服务延迟。生成侧沿用解析网络模型。

ASTRA 支持连续载入执行图、回收已完成节点和通信回调，并允许取消带宽重分配后失效的[定时事件](llmservingsim/astra-sim/extern/network_backend/analytical/common/event-queue/)。[性能采集模块](llmservingsim/profiler/core/hooks/)适配 PyTorch 的 CUDA 计时接口，将采集器初始化移出计时区间。

## verl 与 Megatron Bridge

- **分批与配置**　[序列均衡模块](verl/verl/utils/seqlen_balancing.py)根据进程组选择元数据张量的设备，使 CPU/Gloo 可执行原生分批逻辑。[Megatron Bridge](megatron_bridge/SOURCE.md)延迟导入训练依赖，配合 [Core 配置补丁](megatron_bridge/patches/core_v0.18.0-configuration-only.patch)在无权重配置转换时保留形状与并行校验。
- **视觉模型与评分**　[FSDP2](verl/verl/workers/engine/fsdp/)在包裹模型前应用视觉参数冻结设置，保留视觉前向及完整权重发布。[Qwen3-VL 价值模型](verl/verl/models/transformers/qwen3_vl_value.py)和 [MCore 接口](verl/verl/models/mcore/bridge.py)为独立 critic 接入标量价值头。[奖励循环](verl/verl/experimental/reward_loop/reward_loop.py)将图像和视频随文本传给分类接口。
- **多角色执行**　[Megatron 并行上下文](verl/verl/workers/engine/megatron/parallel_context.py)按并行布局缓存通信组，在执行和导出权重时切换到对应角色。[vLLM 权重传递](verl/verl/workers/rollout/vllm_rollout/)支持用 `VERL_RUN_ID` 隔离并发任务。[同步训练器](verl/verl/trainer/ppo/v1/trainer_base.py)支持配置采样轮询间隔。

## 对照工具补丁

下列补丁用于独立对照，适用版本见[补丁来源](VENDORED_SOURCES.md#对照工具补丁)。

| 补丁 | 用途 |
|---|---|
| [ReaL 同步](realhf_sync_fix.patch) | 修正多次 actor 调用的同步目标，避免共置设备重复计时。 |
| [ReaL 容量](realhf_capacity_fix.patch) | 按实际参数形状和分片计算存储量，去除共享模型的重复驻留。 |
| [ReaL 带宽](realhf_bandwidth_fix.patch) | 让参数重排模块按 B/s 读取同机带宽。 |
| [ReaL 参数布局](realhf_parameter_family_fix.patch) | 按参数族传入形状、切分轴、rank 映射和费用，保留原有重排调度。 |
| [SimAI Analytical 本地通信](simai_analytical_local_dp_fix.patch) | 修正单节点 DP 和专家数据并行组的带宽分支，处理单设备及空消息。 |
