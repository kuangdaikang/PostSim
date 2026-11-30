# 上游源码与本地改造

本文件记录当前保留的接口、正确性修复和执行优化，不再逐次记录校准过程。来源、完整 commit 和许可证见 [VENDORED_SOURCES.md](VENDORED_SOURCES.md)；baseline 的输入与建模边界见 [BASELINE_PROTOCOL.md](BASELINE_PROTOCOL.md)。更新于 2026-11-29。

PostSim 运行后端与独立 baseline 分开维护。`simai/`、`llmservingsim/`、`verl/` 等按普通源码快照管理；`realhf/`、`simai_baseline/`、`llmservingsim_baseline/` 保留独立 checkout，不以 PostSim 的扩展执行器替代原工具。

## 1. SimAI / SimCCL：统一事件执行与通信

基线为 SimAI `a57d765`，SimCCL 和配套网络依赖固定在来源表所列版本。保留原训练前端，新增显式 DAG 入口；计算、collective 和通信流仍在原生事件时间线上执行。

| 改造位置 | 当前行为 |
|---|---|
| `workload/PostSimDag.{cc,hh}`、`Workload.{cc,hh}` | 读取 `POSTSIM_DAG_V4`，支持计算、host、transfer、collective 及零耗时状态节点。节点按依赖就绪，各 rank 的计算、通信、host、copy 槽分开；不把主机搬运占在 GPU 计算槽上。旧 V1–V3 输入不再保留。 |
| `workload/PostSimEvents.hh`、`Layer.{cc,hh}`、`system/Sys.{cc,hh}` | 可选节点开始/完成和 rank 完成通知，由上层确认后继续原调度。状态边界与数据可消费边界一致；延迟参数使用 64 位 Tick，避免长准备任务溢出。 |
| `PostSimDag` 的组表、`Sys`、`MockNcclGroup` | 显式记录 TP/DP/EP/DP_EP 的实际成员和独立 collective 序号，不给无关 rank 加通信或屏障。AllGather 字节为本 rank 输入；ReduceScatter/AllToAll 为本 rank 待分发总量。 |
| `PostSimDag`、`MockNcclGroup`、`NcclFlowModel` | AllToAll 可接收逐 peer 字节矩阵，零消息不补字节；按实际入站流登记接收，支持仅接收 rank。小于 rank 数的 AllReduce 采用原始载荷的归约链＋广播链，不再因分块截零而卡住。 |
| `PostSimDag` 的传输资源 | CPU↔GPU 搬运按资源路径共享带宽，在传输到达/完成时更新 max-min 分配；完成回到原事件队列。带宽、路径和延迟由硬件输入提供。 |
| 原生网络前端 | 修复内部 ns 延迟被重复乘 1000；`AS_SEND_LAT` 的公开 us 单位保留。直连无 NVSwitch 时不创建空 NVLS 通道；实际路由表选端口。可选包级路径另修复极小包漏通知及多包流过早完成。 |

交互入口使用 `POSTSIM_NATIVE_EVENTS=1` 和 `POSTSIM_NATIVE_SINGLE_LP=1`，避免多逻辑分区输出乱序。Python 适配器只接受合法任务事件刷新无进展超时，普通日志不会延长保护；该保护不进入模拟时间。正式调用清除外部 shell 的 `AS_*`/`SIMAI_*`/`NCCL_*` 覆盖，仅应用硬件文件声明的环境参数。

### FlowSim 接入与大规模修复

默认 `simai.network_backend=flowsim`。直接编译第三方 `liecn/SimAI@446d78d` 的 `Topology`、`Chunk`、`Device`、`Link`、`Type`、`EventQueue` 核心，保留其许可证；没有用自写模型冒充上游 FlowSim，也没有替换整套 SimAI 版本。`FlowSim.{cc,h}` 和 `PostSimFlowSim.cmake` 将核心接到现有路由、SimCCL 回调和事件时钟；传输不生成数据包。显式 `ns3` 入口仅作通信核对保留。

- **时间与完成语义：** 新流到达前先结算活动流；保留小数字节进度，完成 tick 向上取整。同刻完成先释放链路再回调，避免重入重复完成；序列化后释放带宽，按原 ACK 可见边界补传播时间，不重复收启动成本或包头膨胀。
- **求解效率：** 保持渐进填充的公平带宽规则，维护链路剩余带宽和未定速流数，同速瓶颈一起处理；每个 topology 只保留最早完成事件，活动流连续存放并稳定删除，跳过同 tick 的零进展推进。没有使用到达合并近似。
- **SimCCL 通道正确性：** Ring AG/RS/AR 按 NCCL 2.30.7 的消息大小、协议和线程阈值选择实际通道，缓存键包含通信组，余数字节完整分配；`Sys` 传实际通道范围。此项可能改变模拟时间，应与只优化数据结构的改动区分。
- **通信图回收：** 仅 PostSim 显式组采用消费式缓存；每个 rank 领取其 `shared_ptr<FlowModels>` 后移除缓存所有权，最后一个 GPU rank 领取后才清除条目、计数和 peer 矩阵。活动 phase 的执行副本不变，原 Megatron 模板组继续复用原缓存。回收 phase 独占 QP/latency 表、一次性发送上下文及未登记接收上下文，保留网络仍持有的回调。
- **DAG 加载：** 同一原生进程只解析一次全局图，按 rank move 移交节点，共享只读通信组表，交换节点不再重复解析。Python 流式导出、减少全文复制与操作索引；执行成功后保留工作量摘要，允许清理已用中间图。这不是跨候选图或结果复用。

执行优化与回收已用混合通信图逐事件对照；64-rank/64-phase 的 98,496 条事件、512-rank 故障前缀及 EP128 混合图的 rank 完成时刻均保持一致。所有权检查覆盖慢 rank、重叠 collective 和回调重入。原始验证见 [网络验证](../../.artifacts/design_campaign/network_validation/README.md) 和 [回收验证](../../.artifacts/design_campaign/network_validation/memory_reclaim/README.md)，不以这些局部检查替代整程精度数据。

## 2. LLMServingSim / ASTRA：生成调度、成本与状态接口

基线为 LLMServingSim `b09c7aa`、ASTRA `d3d068f`。保留其 scheduler、批次 padding、分块 prefill、KV 准入和原生 collective 展开，接入 PostSim 的模型配置、算子成本与状态边界。

| 改造位置 | 当前行为 |
|---|---|
| `serving/core/{utils,hardware_defaults,trace_generator}.py` | 支持外部模型/性能根目录和 `cost_provider`；缓存包含来源根目录，无目标 profiling 目录时按结构展开层栈。成本仍来自公共算子库；不回填整角色或世界模型整调用耗时。 |
| `config_builder.py`、`hardware_defaults.py`、`profiler/perf/*/hardware.yaml` | 读取硬件公共链路、endpoint 和 collective 分类参数并检查适用组；保留显式输入优先级。目标 HBM 带宽传给 `local-mem-bw`，不截断小数。PostSim 与 baseline 使用各自硬件目录。 |
| ASTRA `Workload`、`congestion_unaware/main.cc` | `phase` 在原时间线上载入各 rank 的后续图；命名 `pg_name` 选择显式组，否则保留原 `involved_dim`，避免把 TP 通信扩大为 world。状态节点开始/完成通知保留图内依赖，0 ns 跳过节点也有完成通知；零耗时 phase 不额外增加 idle 量子。 |
| `PhysicalNetwork.{cc,hh}`、`config_builder.py` | 接收公共物理拓扑与 rank 映射，按端点路径的瓶颈带宽及传播延迟建模；GPU 不中转，无法唯一确定的路由明确拒绝。保留无拥塞直通近似，不增加物理域解析层。 |
| `system/MemBus.cc` | 本地 Ring 的 Fast 路径也读取配置的 endpoint 服务延迟，缺省仍为上游 10 ns，不再写死绕过输入。 |
| analytical `CommonNetworkApi`、`CallbackTracker`、`ChunkIdGenerator`、`Workload` | 释放到达参数、collective 通知和完成节点映射；同标签同端点大小已无在途项且收发编号匹配后，才回收历史计数，保留晚接收与回调重入。 |

**模型扩展。** `moe_execution.py` 和 trace/config 入口支持外部算子成本、TP/engine-DP/EP 布局、必要内部序列切分及 ragged AG/RS。参考执行为 BF16 Triton 专家和均匀专家负载；按实际 gathered token、专家 assignment、padding 和复制展开 gate、routing、GEMM、激活、合并工作。独立 DP 引擎不加跨引擎屏障，EP 成员参加必要通信但不伪造请求或 KV。

**请求级 PD。** `config_builder.py` 接收显式物理 rank 与独立 P/D 组；`trace_generator.py`、`moe_execution.py` 和 Chakra converter 以 `COMM@group` 绑定已有 `pg_name`，不增设虚拟接收 GPU。`scheduler.py` 在 prefill 完成后保留源 KV，接收端先预留页、收到完成事件后才调度 decode；首 token 由 P 产生。ASTRA `congestion_unaware/main.cc` 新增 `transfer`/`PostSimTransfer` IPC，调用原生 SEND/RECV 接口，在现有事件队列内与计算并行；未修改网络求解公式。未启用请求交接的上游与合置路径保持原行为。PostSim 侧统一管理路由、分片、两池驻留和发布，验证入口为 `test_generation_pd` 及合置回归。

**VLM/规划 PD。** ASTRA `main.cc` 增加 `media`/`PostSimMedia` 通知，执行生成中途的 CPU→GPU 上传和 GPU 转换，保留其他实例的执行。主机链路的 max-min 共享算法从 `PostSimDag.cc` 原样抽到 `PostSimHostTransfers.hh`，SimAI 与 ASTRA 通过各自时钟/定时器调用同一实现；生成 collective/KV 的网络公式未改。ASTRA `EventQueue/EventList` 增加待执行定时器取消，用于重新分配传输带宽，避免失效定时器推进时钟。GPU 转换只提交到已空闲的 rank，该实例在转换完成前不发射模型图。PostSim 共用现有视觉算子展开、规划调用和双侧发布；验证见 `test_generation_pd_vision`、`test_planning`、`test_transfer_resources`。本次未修改 verl 或已有实验配置。

请求级 PD 需要重建 ASTRA，并同步**实际 Python 环境中导入的** `chakra/src/converter/llm_converter.py`。本地环境已同步；本次 editable 安装遇到上游 `build_grpc` 配置错误，因此仅更新该已安装 converter 文件，未更换 protobuf 或其余依赖。

VLM 媒体事件与共享主机传输实现更新后需同时重建 ASTRA 和 SimAI；此项不修改 Chakra 图格式，无需再次更新 converter。

Qwen3-VL 首次消费媒体时插入视觉算子、实际 TP 通信及 DeepStack 工作；编码器预算与媒体 span 约束 prefill。输出可跨分块持有，在消费或抢占时释放；权重、非权重静态缓冲、动态编码输出和主要工作区分开记账。视觉前端和 iVideoGPT 编解码均查算子成本，旧整视觉/整世界调用成本入口已删除；iVideoGPT 自回归由 LLMServingSim 展开，完整图由 PostSim 的统一执行接口提交。

`postsim_task=classify` 提供奖励模型的完整 prefill、LAST pooling、类型转换及标量头路径，不执行 decode、sampler 或 LM 词表头。纯文本与多模态均使用相应骨干和原有 KV 准入规则。

**采集兼容与效率。** profiler 的 `cuda_timing.py` 兼容 Torch 接口变化，仍按关联 CUDA 活动计设备时间；`history.py`、`extension.py` 向量化历史并把采集器对象构造移出计时区。运行 trace 以字段行直接传给图转换，避免无条件写出再读回文本；调度和模拟事件不因此变化。多批次原生检查覆盖 DP/EP 连续推进及对象回收，详见 [ASTRA 生命周期验证](../../.artifacts/diagnostics/astra_lifetime/summary.json)。

## 3. verl / Megatron Bridge：真实配置与运行修复

verl 当前源码快照基线为 `1876b06`，其包内版本文件仍写 `0.9.1`；这里不以版本字符串代替 commit。Bridge 使用官方 0.5.2 wheel 源码，与 Core 0.18.0 配对，来源和配置补丁复现方法见 [SOURCE.md](megatron_bridge/SOURCE.md)。

| 改造位置 | 当前行为 |
|---|---|
| verl `utils/seqlen_balancing.py` | 元数据 collective 临时张量使用进程组支持的设备，原分批函数可在 CPU/Gloo 上核查，GPU 路径保持其设备。 |
| verl `trainer/ppo/v1/trainer_base.py` | ReplayBuffer 读取 `trainer.v1.sampler.poll_interval`，缺省仍 2.0 s；运行探针在 PostSim/实验工具侧安装，不把轮询等待误当算子设备成本。 |
| Bridge `peft_bridge.py`、`train_utils.py` 及配置转换入口 | 延后无权重配置转换不需要的 LoRA/TE 导入；`configuration_only` 模式只跳过执行依赖可用性检查，形状和并行校验保留。Core 的配套补丁仅用于 CPU 准备环境，真实执行默认仍检查依赖。 |
| verl `workers/config/engine.py`、`engine_workers.py`、FSDP `utils.py`/`transformer_impl.py` | FSDP2 实际执行 `freeze_vision_tower`，在包裹前关闭视觉参数梯度；前向、参数存储与原生完整权重发布保留。 |
| verl `models/transformers/qwen3_vl_value.py`、`utils/model.py`、MCore/Bridge 价值头 hook | 提供独立多模态 critic：真实 Qwen3-VL 语言骨干＋标量价值头，处理嵌套 `language_model.output_layer` 及相应权重加载差异，不让普通文本 critic 误接视觉输入。 |
| verl `workers/engine/megatron/parallel_context.py`、`transformer_impl.py` | 按 TP/PP/CP/EP/ETP 缓存与激活角色并行上下文，包括惰性权重导出，防止独立 critic 的 EP1 覆盖 MoE actor/reference 的 EP2；不销毁其他角色通信组。 |
| verl `vllm_rollout.py`、rollout `utils.py` | 权重传递 IPC 可用 `VERL_RUN_ID` 隔离独立 Ray 集群；未设置时保留原 Job ID。采集器按运行目录提供唯一标识，避免两个集群同为 `01000000` 时 socket 冲突。 |
| verl `experimental/reward_loop/reward_loop.py` | 神经奖励分类保留 prompt/answer 及图片/视频，通过原生 chat classification 传媒体；不再丢成纯文本。无法一致表达的视频元数据组合明确拒绝。 |

视觉参数不更新并不意味着无需发布：保留 verl/vLLM 原生完整导出、二级休眠丢弃权重及后续恢复流程，没有增加视觉权重缓存优化。以上真实配置、FSDP/Bridge 价值头及并行上下文有定向 CPU/Gloo 检查；MoE actor＋独立 critic 的上下文修复另经原配置四卡真机完整运行核查。具体数据在原采集归档中，本文档不重复逐轮记录。

`ivideogpt/` 保持官方 `d601d5c` 源码不变，作为动作条件生成和视频 tokenizer 结构依据；模型权重不随源码提交。其仿真展开在 PostSim 中实现，不是上游数值执行补丁。

## 4. 独立 baseline 的本地修复

只修已有功能和输入接口，不移植 PostSim 状态时间线、调度或未覆盖阶段。当前实验方式与输入版本以 [BASELINE_PROTOCOL.md](BASELINE_PROTOCOL.md) 为准，结果见 [正式对照](../../.artifacts/experiments/dac2027/baselines/comparison.md)。RLinf 已退出当前对照。

| 工具与补丁 | 保留的修改 |
|---|---|
| ReaL `be75fce`：[sync](realhf_sync_fix.patch) | 修正多 actor 调用的同步目标与共置双端重复计时，先绑定所有配置，由一个同步事件占用两端设备并集；修正依赖初始化。 |
| ReaL：[capacity](realhf_capacity_fix.patch) | 参数按真实形状/目标精确计数；相同模型、物理布局与策略去重常驻，保留不同模型和活跃对象。常驻/临时分类及目标分片字节由输入适配，不增加存活时间线。 |
| ReaL：[bandwidth](realhf_bandwidth_fix.patch) | 原重排 planner 接收硬件同机 B/s 参数，保留其原生切片、广播及 interval 费用。 |
| ReaL：[parameter family](realhf_parameter_family_fix.patch) | 接收参数族形状、TP 轴、实际 rank 映射和逐 rank 费用；由原 DP/TP planner 处理稠密/专家参数族。布局标识触发定向同步并参与常驻去重；嵌套配置统一转字典比较。不增加 EP 通信调度。 |
| SimAI Analytical：[local DP](simai_analytical_local_dp_fix.patch) | 单节点 DP/DP_EP 使用原同机带宽分支，避免 TP2/NIC 整除为零导致负带宽溢出；单 rank/空消息为零，非法带宽报错。 |
| LLMServingSim：[synthetic MoE](llmservingsim_synthetic_moe_input.patch) | 原组件接口接受明确标记的算子合成数据，保留形状、布局、覆盖及校验要求，不把合成输入伪称原生采集；原插值、调度和通信不变。 |

ReaL 的有效层输入由目标算子、串行通信/搬运和通用提交公式合成，不调用 PostSim DAG；SimAI/AIOB 保持原计算窗口口径，LLMServingSim 保持设备成本口径。提交经验值、dtype 和 grouped GEMM 实际调用计数等输入约定只在 baseline 规范维护，避免在此重复成另一套配置。

独立包级诊断构建曾应用空 NVSwitch 和直连路由兼容修复；该诊断不产生正式 baseline 结果。PostSim 与 baseline 的 endpoint 等参数各自在对应硬件配置中维护，不因任一默认值调整自动重算已固定结果。
