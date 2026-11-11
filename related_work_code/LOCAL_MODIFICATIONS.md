# 本地模型与后端改动

更新日期：2026-11-09。下载基线见 [VENDORED_SOURCES](VENDORED_SOURCES.md)；后端源码与核心模块分开迭代，由同一 PostSim 仓库管理。下面记录目的、接口和已验证范围。

**2026-10-22 目录与版本管理调整：** `related_work_code` 移入 PostSim，仅将 SimAI、LLMServingSim、verl 及已初始化依赖纳入普通源码快照。原 `.git`/`.gitmodules` 备份到工作区 `.artifacts/source_git_metadata/20261022_postsim_vendor/`，保留上游许可证及基线版本。更新调用路径、verl editable 安装入口、原生构建软链接和生成的 CMake 缓存路径；没有改变后端算法或重新测量成本。其他参考源码、构建输出及历史调研不纳入提交。

## Baseline同步执行与输入核查

**2026-11-02，ReaL既有同步功能修复：** 上游`be75fce`的`csrc/search/{rpc.cpp,rpc.hpp,simulate.cpp}`修改保存为[realhf_sync_fix.patch](realhf_sync_fix.patch)。先绑定所有执行配置，同布局old-logprob不再覆盖异布局生成目标；每次重分配由一个占用两端设备并集的事件执行，避免共置时双端重复计时。同步修复临时图传参、依赖初始化与临时入度，保留连续更新、根调用及尾部同步。10种可手算夹具通过ASan/UBSan，54轮重跑只增加原planner已有同步成本，计算、容量与性能输入不变；未扩充FSDP或卸载模型。当前只验证一个异布局目标，多目标布局未经验证。夹具与结果见[ReaL核查](../../.artifacts/experiments/baselines/real/comparison.md)。此步保留上游带宽，后续硬件对齐见下项。

**2026-11-03，ReaL容量修正与输入适配：** 在同步补丁之后应用[realhf_capacity_fix.patch](realhf_capacity_fix.patch)。`estimate.py`复用原生张量形状计数，并允许输入目标精确参数数目；`rpc.cpp`按模型身份、物理布局、并行策略去重常驻，保留不同模型/布局与活跃占用。获确认后，[驱动](../../.artifacts/validation_tools/baseline_real.py)仅将目标FP32参数/梯度和AdamW矩的分片字节映射到原有peak/static接口，未添加FSDP通信或存活时间线。每卡组合预算从217.23降至91.54 GiB，54轮通过139.80 GiB容量检查；80 GiB仍被拒绝。该容量修正没有改变预测时间，后续时间输入修正见下项；原临时内存启发式保留，不能称为峰值精度验证。原10项同步检查和新增共享、参数/字节检查通过，补丁顺序应用与当前源码一致。

**2026-11-03，ReaL有效层输入与硬件对齐：** [带宽补丁](realhf_bandwidth_fix.patch)仅为原`bcast_cost/compute_cost`开放同机B/s参数；驱动读取硬件文件的90 GB/s，原planner、跨机公式及每段30 ms常数保留。按用户确认，驱动将目标FSDP2的算子、串行AllGather/ReduceScatter、梯度累加、分片优化器和reference共享PCIe搬运合成有效层profile；不执行PostSim的DAG/状态/预取模型。重计算只把decoder算术计入backward，避免原额外forward重复聚合；root工作并入head，优化器含范数与裁剪。54轮重跑完成，生成预测和容量不变；三组最小误差轮次由约−80%变为−34.42%/−34.36%/−23.89%。检查覆盖字节口径、分片、共享链路、重计算去重、阶段闭合及三份补丁重放。CPU服务仍无匹配输入，重分片仍用原DP/TP布局；没有整角色实测回填或正式库修改。

**其他输入核查：** SimAI Analytical的`Layer.cc`使用`bytes/1024³`，驱动把90 GB/s转为83.819 GiB/s传入`-nv`；保留原生消息尺寸效率公式，没有修改模型代码。RLinf保持既有合成输入，未继续调参；此前独立整角色实测输入只保留作历史诊断，已退出主对比与排名。当前结果见[对照报告](../../.artifacts/experiments/baselines/comparison.md)，未修改正式成本库。

## 1. SimAI：保留原生模型，增加事件协同

**独立baseline构建说明：** 本轮正式对照使用未修改的SimAI Analytical与LLMServingSim/ASTRA/Chakra建模代码，配置/成本输入转换由`.artifacts/validation_tools/compare_stage_combination.py`执行。生成系统模板的endpoint按所用通信曲线设为1300 ns，不添加配置继承机制。另行核查ns-3时，仅在构建副本修复空NVSwitch列表访问和错误路由表选择，补丁见[no_nvswitch.patch](../../.artifacts/builds/simai_baseline_ns3/no_nvswitch.patch)、[direct_route.patch](../../.artifacts/builds/simai_baseline_ns3/direct_route.patch)；后续端点单位和8B AllReduce问题未继续修复，诊断数值不用于正式精度。此处与下列PostSim运行后端的扩展分开维护。

基线 `a57d765`；SimCCL 与 ns-3 使用固定子模块版本。原训练前端保留，新增 FSDP2 DAG 入口；计算等待、算法/协议、流与网络时间继续交给原生内核。

| 文件 | 最小修改与原因 |
|---|---|
| [PostSimEvents.hh](simai/astra-sim-alibabacloud/astra-sim/workload/PostSimEvents.hh) | 新增可选开始/完成/rank 结束通知；确认后继续原调度，不计入仿真时间 |
| [PostSimDag.cc](simai/astra-sim-alibabacloud/astra-sim/workload/PostSimDag.cc)、[PostSimDag.hh](simai/astra-sim-alibabacloud/astra-sim/workload/PostSimDag.hh)、[Sys.cc](simai/astra-sim-alibabacloud/astra-sim/system/Sys.cc) | 新增显式依赖入口，沿用原事件队列和 collective；以序号绑定 world/DP 上下文，AG 本地输入转总字节；保留 0ns 状态节点，新增独立 host 槽承载主要切换等待，不占用 GPU 计算槽 |
| [Layer.cc](simai/astra-sim-alibabacloud/astra-sim/workload/Layer.cc)、[Layer.hh](simai/astra-sim-alibabacloud/astra-sim/workload/Layer.hh) | 在计算 getter 和已有通信数据集的生命周期处通知；保存通信任务 ID，完成采用原生 process_time 之后的可消费边界 |
| [Workload.cc](simai/astra-sim-alibabacloud/astra-sim/workload/Workload.cc)、[Workload.hh](simai/astra-sim-alibabacloud/astra-sim/workload/Workload.hh) | 保留原遍历及通知；识别 `POSTSIM_DAG_V1/V2` 后委托新前端，不强套 Megatron 模板 |
| [AstraSimNetwork.cc](simai/astra-sim-alibabacloud/astra-sim/network_frontend/ns3/AstraSimNetwork.cc) | 最终完成时间与单逻辑分区；尊重已有 `AS_LOG_NAME`，日志写入本次目录 |
| [entry.h](simai/astra-sim-alibabacloud/astra-sim/network_frontend/ns3/entry.h) | 内部延迟表已是 ns，去掉额外 ×1000，改用显式 `NanoSeconds`；`AS_SEND_LAT` 按公开接口保留 us，先转 ns 一次 |
| [flowsim/](simai/astra-sim-alibabacloud/astra-sim/network_frontend/flowsim/)、[FlowSim.cc](simai/astra-sim-alibabacloud/astra-sim/network_frontend/ns3/FlowSim.cc)、`FlowSim.h`、`PostSimFlowSim.cmake` | 直接编译上游流级执行核心；薄适配层连接现有路由、SimCCL 回调和 ns-3 时钟；原手写分配实现已移除 |
| `entry.h`、`AstraSimNetwork.cc`、`common.h` | 默认选择流级传输，绕过包发送；保留显式 ns-3 路径；检查不支持的路由、丢包与故障配置 |
| [MockNcclGroup.cc](simai/SimCCL/src/mock/v2.30/MockNcclGroup.cc) | Ring AllReduce 只保留能承载非零分块的通道；无 NVSwitch 时不构建 NVLS 通道，修复直连拓扑初始化空索引 |
| [qbb-net-device.cc](simai/ns-3-alibabacloud/simulation/src/point-to-point/model/qbb-net-device.cc)、[rdma-hw.cc](simai/ns-3-alibabacloud/simulation/src/point-to-point/model/rdma-hw.cc) | 用 UDP 类型识别数据包，修复极小包漏通知；仅最后有效载荷发送后通知 flow 完成，修复多包过早完成 |
| [SimAI 适配器](../src/postsim/backends/simai.py)、[DAG 后端](../src/postsim/backends/simai_dag.py)、[同步协调](../src/postsim/backends/synchronous.py) | 原生 IPC 与 DAG 转换，训练/前向/sleep/发布路由、节点事件及同步时间偏移；复用原角色和账本，不重跑计算/通信 |

`POSTSIM_NATIVE_EVENTS=1` 启用确认通知，`POSTSIM_NATIVE_SINGLE_LP=1` 选用原生 MTP 的单逻辑分区配置；未设置时保留原入口。适配器使用一个 CPU 仿真线程。自动分区即使仅一个线程仍可能乱序输出事件，因此交互路径显式采用单分区；这不意味着所有配置下两种分区方式逐流数值必然相同。

**FlowSim 源码接入（2026-10-31）：** 从第三方 `liecn/SimAI@446d78dbc07d2a6f7e4ef96a250a13ca0c4c2042` 引入 `flowsim/` 下的 `Topology`、`Chunk`、`Device`、`Link`、`Type` 和 `EventQueue`，保留上游许可证。构建直接编译其四个 `.cc` 文件，原手写流分配内核已删除。`Topology::update_link_states()` 与 `calculate_bottleneck_rate()` 保持上游原文；实际发送调用 `Topology::send_with_batching()`。未引入旧分支的主程序、路由前端和独立执行循环，本地 SimAI/SimCCL 基线不变；这是外部分支核心接入，不称为 SimAI 官方流级实现。

必要修改限定为：

- `EventQueue.cc/.h` 保留调度/取消接口，接到当前 ns-3 时钟；事件执行或取消后清理索引，不另设时间轴。
- `Topology.cc/.h` 在新流加入前结算旧流进度；同刻完成的流先释放链路，再回调，避免重入和重复完成；完成 tick 向上取整并回收已完成对象。带宽分配函数不变。
- `Chunk.cc/.h` 保留小数字节进度，避免小带宽/短间隔反复截断；`Device.h`、`Link.h` 补 include guard。
- 移除固定包头膨胀，配合现有有效载荷带宽；序列化后释放带宽，薄适配层按原 `qp_finish` 的 ACK 可见语义加往返传播，再通知接收完成。启动成本仍由当前 SimCCL 提供，不重复计费。
- `PostSimFlowSim.cmake` 与 `tools/build_simai_ns3.py` 将上游核心和桥接文件加入原生目标；源码与构建分离，可增量编译。

`simai.network_backend` 及原生缺省值均为 `flowsim`，可显式选 `ns3`；Python 核对原生实际选中的模式。FlowSim 使用 ns-3 单逻辑分区事件时钟，但不生成传输数据包；生成侧通信仍由 LLMServingSim 执行。独立双向链路与唯一最短路径可执行；ECMP、NVLS、故障及非零丢包明确拒绝，包队列、PFC/ECN和重传不覆盖，PXN等多节点行为未验证。硬件参数和成本表未改动。

验证通过：直接编译上述源码的7种共享/到达/回调场景，以及两模式AG/RS/AR、计算通信重叠、小型完整GRPO和主机传输检查。保留的Qwen3-8B暖轮更新DAG复跑耗时 **11.37 s**，原ns-3对照为 **206.61 s**，本例约快18.2倍；22798个执行任务、1888条点对点流及字节量一致，预测更新均约2.75518 s，仅差13 ns。计时包含原生执行和Python交互，不含完整状态账本；这是单图效率与行为对照，不是整程加速或真机精度验证。此前手写版本9.21 s结果标为历史，见[对照数据](../../.artifacts/experiments/verl_calibration/native_validation_timing_20261030/simulation_comparison/flowsim_check/comparison.json)。

**保留与扩展边界：** 原 workload 和 SimCCL/ns-3 执行保留；SimCCL/ns-3 子模块仅做上表三文件的必要修复。原入口已核对四虚拟 rank 的 TP=2/DP=2；新 DAG 使用 world/DP 组，每 rank 一计算/一通信/一 host 槽，支持多次更新与状态边界。少于 rank 数的 AllReduce 字节输入明确拒绝；更小粒度消息、其他并行模式和实际流仍需按需扩展，不能泛化为全部验证完成。

**2026-10-27 物理直连拓扑：** 本机 H200 NVL 的组内连接为 GPU 点对点链路。移除虚拟 NVSwitch 后，原代码分别在 NVLS 通道初始化和同机路由选择处失败；仅给 `MockNcclGroup.cc` 的空 switch 表返回空通道，并让 `rdma-hw.cc` 按实际存在的路由表选端口。保留 Ring、发送启动延迟和 ns-3 包模型。增量编译后，CPU 检查通过两卡直连 AG/RS/AR、LLMServingSim 对应网络和原有虚拟 switch 回归；另核对四卡均匀直连 clique。测试使用显式合成传播延迟，仅证明输入/执行支持，不是物理时延或精度验证；不覆盖跨 NUMA 的非均匀八卡拓扑。

构建（从 PostSim 仓库根目录执行；源码快照已包含必要依赖）：

```bash
python3 tools/build_simai_ns3.py --repository related_work_code/simai \
  --output ../.artifacts/builds/simai_ns3
nice -n 10 cmake --build ../.artifacts/builds/simai_ns3/cmake \
  --target scratch_AstraSimNetwork --parallel 2
```

初始化脚本要求新建输出目录；原生前端、SimCCL 及上述两个 ns-3 文件链接到源码，便于增量编译，其余 ns-3 为固定快照。构建只用两个低优先级任务，无需 GPU；Analytical 独立参照已重新编译并通过原检查。

**2026-10-18 单位核查：** 8 字节归约检查区分了默认纳秒表和 `AS_SEND_LAT=123` 微秒覆盖。原代码把内部表再次 ×1000；改为显式 `NanoSeconds`，覆盖参数单独由 us 转 ns，保留公开约定。仅修复所下载基线，不修改算法或协议；一次性检查 JSON 已清理，修复说明保留于此，不据此推断 SimAI 论文精度。

**主要切换成本扩展：** 仅在 `PostSimDag.cc/.hh` 增加 `host` 类型及忙闲标志，复用 `Workload_Wait` 定时，不占计算槽、不推进 collective 序号。重新编译后验证 host/GPU 可并行、依赖通信等待 host 完成，状态仍按节点提交。阶段缓冲模型也只生成聚合 host 成本，预算、池复用及性能表均在 PostSim；未修改 SimCCL/ns-3 算法或生成调度器。

**2026-10-21 共享主机传输：** `PostSimDag.cc/.hh` 增加 `transfer` 节点、每 rank 独立 copy 槽和 `POSTSIM_DAG_V2` 路径/资源输入，`Workload.cc` 及 Python `simai.py/simai_dag.py` 识别 V2。带宽使用原生 ns-3 时钟上的流体 max-min 公平共享，活动传输开始/结束时更新；最后完成通过零延迟事件返回 Sys，保留其清理和最终完成通知。V2 要求单逻辑分区，不修改 SimCCL 的 GPU collective 算法或 ns-3 包模型。链路延迟仅表示物理路径，未计逐参数 CPU/API、pageable staging 或 HBM 与计算竞争。新增四项 CPU/native 测试核对共享/独立路径、错峰分配、私有瓶颈以及完整 reference copy/cast/AG 的状态释放；原生训练与生成协同回归通过。未据此调整历史精度结果。

**2026-10-21 长延迟溢出修复：** 主要准备成本的局部诊断触发 2.392 s host 节点，原 `Sys::generate_time(int cycles)` 将 64 位纳秒 Tick 缩为 32 位，导致超过约 2.147 s 的延迟无法完成。仅将 `Sys.cc/.hh` 的该参数改为 `Tick`，沿用原时间换算与调度，未增加资源模型。新增长延迟回归修复前复现失败，修复后与既有 host/GPU 并行、通信依赖检查共 3 项通过。历史完整对照 15 张图的最大单节点延迟为 0.353 s，未触及该边界，不能用此次错误解释其精度差额；失败诊断已单独保留，见[本轮记录](../../.artifacts/experiments/verl_calibration/major_prepare_calibration_20261021/summary.json)。

**2026-10-20 前向提交/就绪对照：** 本轮无新增第三方源码修改。曾使用精确匹配两个暖轮的 CPU 成本做局部诊断；该专属查表接口及旧开发说明现已删除。正式路径使用事务位置的通用 CPU/VMM 预设并保留执行依赖，不再维护这条诊断分支；历史整程结论不改报。

**早期接入验证：** [Qwen3/H200 记录](../validation/postsim_qwen3_h200_grpo.json)以匹配模型和计算表完成八阶段、一轮两次优化器更新及 V2 发布；47 项回归中 46 通过、1 项可选 GPU 测量跳过，实际 verl CPU/Gloo 已启用。激活/缓冲采用主要张量预算，通信参数未完成 H200 校准；这不是端到端精度结论。此前[发布检查](../validation/postsim_publication.json)、[DAG 检查](../validation/postsim_simai_fsdp2_dag.json)保留历史范围，原入口检查继续通过。

**移除旧接法：** 自加的 PostSimGraph 导出器、Layer 导出钩子、Analytical 导出入口和 Python 图转换已删除；Analytical 入口恢复原源码。它们曾替换原 SimCCL 执行，不能代表完整接入。[旧验证](../validation/postsim_simai_shared.json)只对应旧版本，保留历史范围。

## 2. LLMServingSim：生成成本与原生节点协同

**2026-11-09 HBM输入精度核对：** `serving/core/config_builder.py` 原本已用实例 `npu_mem.mem_bw` 覆盖ASTRA模板的 `local-mem-bw`，与local offloading和Graph无关；此前“正式路径仍固定768 GB/s”的审查判断已更正。本次仅删除赋值的 `int()` 截断，保留小数GB/s；没有新增带宽传递接口，也不调整通信曲线或endpoint默认。新增一项真实配置生成回归，覆盖4800及3350.125 GB/s、缺省及显式endpoint，仅CPU检查通过。

子模块基线 `d3d068f`。改动位于 [Workload.cc](llmservingsim/astra-sim/astra-sim/workload/Workload.cc)、[Workload.hh](llmservingsim/astra-sim/astra-sim/workload/Workload.hh) 和 [congestion_unaware/main.cc](llmservingsim/astra-sim/astra-sim/network_frontend/analytical/congestion_unaware/main.cc)：

- 用 `pg_name` 选择命名通信组，`phase` 在阶段边界同时载入各 rank 的新图。
- 标记节点开始/完成时通知上层，收到 `continue` 后继续原图；沿用 native 时间与图内依赖。
- 状态失败由 PostSim 终止会话并撤销在途预留，完成前缀保留。
- 本轮仅给 `skip_invalid` 的 0ns 节点补完成通知，保持原跳过逻辑；必要 CPU 记账可以保持 0ns，且不丢失状态完成边界。已增量重编译。

本轮生成侧的最小改动：

| 文件 | 修改与原因 |
|---|---|
| [utils.py](llmservingsim/serving/core/utils.py)、[trace_generator.py](llmservingsim/serving/core/trace_generator.py)、[hardware_defaults.py](llmservingsim/serving/core/hardware_defaults.py) | 增加可选外部模型/性能表根目录，缓存包含根目录；原路径继续作为默认。算子测量保存在 PostSim profiles；生成通信默认值现归后端公共 hardware.yaml 管理 |
| [cuda_timing.py](llmservingsim/profiler/core/hooks/cuda_timing.py) | 兼容 Torch 2.11 缺少 `activity_type`/原始 Python call 记录的接口：用 Chrome 类别识别原生 CUDA API、精确事件树映射线程，仍以原生 GPU 区间和关联 ID 计时；不把 CPU 耗时当 GPU 成本 |
| [history.py](llmservingsim/profiler/core/hooks/history.py)、[extension.py](llmservingsim/profiler/core/hooks/extension.py) | 采集时向量化历史 token、复用形状模板并独立复制可变请求；V2 请求转换及三份计时批次提前到 profiler 外，避免记录采集器自身的对象构造。V1 请求钩子、dummy KV、查询 token、一次预热及三次 GPU 活动计时不变 |

**2026-10-21 可迁移生成成本：** `serving/core/trace_generator.py` 增加可选 `cost_provider`，在没有目标性能目录时由架构配置生成层栈，成本缺失明确报告，不跳过层；原批次调度、KV 与图依赖保留。`serving/__main__.py` 允许实例显式提供 `compute_capability`，不再必须查询目标 hardware.yaml。PostSim 的 `serving_costs.py` 将实际批次映射为局部工作量，与训练共用估算接口；以 H200 FA3 为参考实现估算目标，不要求目标实际库相同。sampler 依据 vLLM0.24 源码区分 <8 序列的 sort 与 ≥8 的 Triton 分支；新增多词表采集保留 GPU 活跃计时，CPU 墙钟不进成本。没有改变原生 collective、调度算法或默认测量行为。

原 profiler、调度、批次与内存模型保留。本机单卡/单层 dummy 采集 Qwen3-8B BF16 TP=1/2，表与范围见 [profiles](../profiles/README.md)；原生通信时延/带宽单独处理，未强行复用其他硬件拟合值。

**2026-10-19 采样成本校准：** 无新增后端源码修改。PostSim 的 `sampler_costs.py` 直接测 vLLM 原 Sampler，将 greedy/半词表的旧口径校正为实际 GRPO 采样参数及 TP gather 后完整词表；仅生成独立的 [sampler 校准表](../profiles/qwen3_h200/serving_range_sampler_v2/README.md)，原 dense/attention/lm_head 表不变，不新增采样或 CPU 同步模拟器。

**2026-10-20 配置接入修复：** 第三方模型源码未改。PostSim 的 [ASTRA 适配器](../src/postsim/backends/astra.py)现在随主网络配置复制并重定位 `collective_networks` 引用，修复按通信类型配置时丢失附属文件的问题；原生回归核对 AR 使用覆盖参数、AG 保留公共参数。H200 外部 cluster/profile 容量改用 CUDA 总量，通信性能参数暂不变，详见[复核记录](../../.artifacts/experiments/verl_calibration/backend_audit_20261020/summary.json)。

**同日空卡复测后：** 第三方源码继续保持不变。沿用后端已有 `_fit` 与 `collective_links`，将独立 TP2 AR/AG 测量形成[外部参数表](../profiles/qwen3_h200/nv6_tp2_collectives.json)并接入 PostSim 示例 cluster；训练通信与计算表不变。12 个原语和两暖轮生成复算完成，未新增大小分段或传输分支模型，残余误差及范围保留在表中。

**2026-10-29 按通信类型选参恢复：** 未修改第三方源码。PostSim 公共链路转换不再清除原生 `collective_links`，通过 `generation.communication_profile` 接入[现有 H200 TP2 参数](../profiles/communication/h200_nvl/nv6_tp2_collectives.json)，检查硬件、rank 与 endpoint。旧 AR/AG 参数等价换算到 1300 ns endpoint，原拟合曲线及数据划分不变；原生附属网络配置与执行路径直接复用，未增加协议或分段模型。

**同日配置整合：** 该轮未修改后端源码，将正式用户入口收敛为硬件与模型/任务描述，原始通信记录退出运行参数入口。正式 SimAI 调用清除 shell 的 `AS_*`/`SIMAI_*`/`NCCL_*` 覆盖，仅应用硬件文件 `simai.environment`；原生算法/协议常数保留为共用参考模型。

**同日生成通信归位：** 公共链路、AR/AG 分类参数和 endpoint 移至 [H200 hardware.yaml](<llmservingsim/profiler/perf/NVIDIA H200 NVL/hardware.yaml>) 的 `defaults`，PostSim 硬件文件移除 `serving_communication`，训练 `interconnect` 不再覆盖生成链路。[hardware_defaults.py](llmservingsim/serving/core/hardware_defaults.py) 与 [config_builder.py](llmservingsim/serving/core/config_builder.py) 增加 endpoint 继承和分类曲线的 rank/endpoint 范围检查，独立运行后端也使用同一参数；显式链路的原有优先级不变。其他硬件未提供可选字段时保持原行为，系统模板默认 endpoint 仍为 10 ns。未修改校准值或通信执行模型，历史测量继续作为证据；当前入口见[配置说明](../configs/README.md)。

当前使用 Congestion_Unaware；网络拥塞、任意在线任务注入与跨角色异步仍待扩展。此前范围见[节点记录](../validation/postsim_node_state.json)和[TP=2 记录](../validation/postsim_tp2_simai.json)。

## 3. verl：此前的 CPU 工作源适配

基线 v0.9.1。仅修改 [seqlen_balancing.py](verl/verl/utils/seqlen_balancing.py)：元数据 collective 的临时张量使用进程组支持的设备，使原分批函数可由 CPU/Gloo 核查；训练 GPU 路径继续使用其设备。该修改不等于已复现控制器的全局 balance/shuffle 规则。

新增运行时分解通过 PostSim 的 `verl_probe.py`/`verl_breakdown.py` 安装观测，不改 verl/vLLM 源码：记录主要缓存回收及 vLLM 休眠/唤醒，按需开启单轮 profiler；默认 `timing` 路径不变。装饰后的异步方法在实际 await 完成后记时，避免把协程创建时间误作执行时间。

**2026-10-19 校准轮询周期：** [trainer_base.py](verl/verl/trainer/ppo/v1/trainer_base.py) 的原生 ReplayBuffer 构造读取 `trainer.v1.sampler.poll_interval`，默认仍为 2.0 秒；自定义 sampler 的构造契约不变。用于短周期对照的 override 为 `++trainer.v1.sampler.poll_interval=0.01`。此前 `gen` 包含每次 2 秒的结果轮询，不能直接当作生成 GPU 耗时。PostSim 的 breakdown 探针每次 `sample` 结束仅写一条聚合记录，包含轮询次数、请求休眠量、实际等待和总耗时，不做逐次文件写入，不新增仿真控制器机制。轮询等待与 GPU 生成重叠，不能从 `gen` 直接减掉累计等待；短周期是新的合法运行配置，不能据此声称原 2 秒路径已经准确建模。

**2026-10-19 主机成本观测：** 未修改额外的第三方源码。PostSim 可选运行时探针以线程 CPU 时钟观察 FSDP hook、`item/bool/cpu`，保留原方法与同步语义；仅在显式启用 `POSTSIM_HOST_PROBE=1` 的 breakdown 模式安装。三轮原生检查及 12 项相关测试通过；观测不是仿真成本模型，未扩展 SimAI host 调度或资源机制。


## 4. 2026-11-06：SimAI 显式通信组与 AllToAll

PostSim DAG 统一为 `POSTSIM_DAG_V3`，移除 V1/V2 读取；组表记录真实成员及 SimCCL 的 TP/DP/EP/DP_EP 类型，节点使用组内序号和全图唯一通信编号。非参与 rank 不补通信、不等待该组；各组可以执行不同集合通信序列。AllGather 输入是本 rank 输入字节，ReduceScatter/AllToAll 输入是本 rank 完整待分发字节。

- `PostSimDag.cc/.hh`、`Workload.cc`：解析组表、按组维护顺序，接通均匀 AllToAll，允许未分配工作的物理 rank 立即完成。
- `Sys.cc/.hh`：移除 DAG 强制 DP/world 的分支，按真实成员创建 communicator 和组大小对应的逻辑拓扑；原生 SimCCL 算法/协议、流生成、FlowSim/ns-3 执行继续保留。
- `SimCCL/src/mock/v2.30/MockNcclGroup.cc/.h`：新增显式成员构造，不通过 TP/DP 度数重新猜成员；flow ID 与详细输出表头在进程内共享，避免多 communicator 冲突或截断已有输出。

通过真实 CPU 后端验证：两卡 world 的 AG/RS/AR 在 FlowSim 和 ns-3 均完成；四卡非连续 TP/DP 子组分别运行不同通信序列，字节和目的 rank 正确，晚启动的无关组不阻塞另一组；四卡 AllToAll 每 rank 向三个远端发送预期字节；无任务 rank 可立即完成，主机传输资源回归通过。未使用 GPU。

本次只接通**均匀 AllToAll**。非均匀专家路由还需要按 peer 字节矩阵扩展原生分发流输入，不以均匀值代替；此次验证不等于 MoE 后训练整程已接通。SimCCL 原生多节点构环要求每节点同成员数和固定跨节点步长；PostSim 对不符合该对称布局的 communicator 明确拒绝，不静默生成错误路由。

## 5. 2026-11-06：iVideoGPT 成本采集准备

新增官方 `d601d5cac9e96c6aa0c17cb37ed6a7c7ca1fb210` 源码快照，源码未改。PostSim 的 `experiments/world_model_costs.py` 复用官方 tokenizer、动作条件 generate 与像素解码；保留零占位帧编码和逐帧 generate 的实际工作，采用 FP32 权重＋BF16 autocast。默认只生成 CPU 测量计划，显式指定单卡运行才加载本地权重。记录独立的整调用 wall/显存与编码、预测、解码 GPU 活动时间，不写入正式成本库。CPU 计划和 trace 归并已验证，真实 checkpoint 的 GPU 执行仍待检查；未下载权重或启动采集。

## 6. 2026-11-06：Megatron Bridge 配置入口与执行依赖分离

保留 verl 默认 NVIDIA Megatron Bridge 0.5.2，与 Core 0.18.0 配对；源码从 verl 官方 wheel 原样保存至 `megatron_bridge/src`，未切换 legacy mbridge。仅修改 `models/conversion/peft_bridge.py`：把 `ModuleDict`、`LoRAMerge` 的导入移到实际使用它们的四个方法，避免无权重配置转换提前加载需要 Transformer Engine 的 PEFT 执行层。模型注册、配置转换公式、映射与执行类本身不变，没有伪造模块或替代模型。

独立 `.venvs/verl_megatron_prepare` 通过 `.pth` 复用现有 Torch/Transformers，并优先加载此 vendor；原 `verl_probe` 不变。当时的 `check_megatron_cpu.py`（现由 `tests/test_verl_source.py` 等覆盖，已删除）用真实 `RankGenerator` 验证 DP/TP/EP 分组，并用三份目标 HF 配置成功执行 `AutoBridge.from_hf_config(...).to_megatron_provider(load_weights=False)`：Qwen3-8B、Qwen3-30B-A3B-Instruct-2507、Qwen3-VL-8B-Instruct。没有下载权重、初始化 CUDA 或编译 TE；这只验证 CPU 配置准备，不表示 Megatron 后训练已跑通。上游依赖本机库可用性自动决定的 fusion 默认值，正式仿真须按目标执行配置处理，不能当作目标 GPU 的执行能力。


## 7. 2026-11-06：生成 DP/TP 的原生维度通信与事件接入

仅修改 LLMServingSim 的 `astra-sim/astra-sim/workload/Workload.cc::issue_comm`：无 `pg_name` 的图不再默认选 world communicator，而是保持空 communicator，沿上游 `involved_dim` 驱动原生拓扑通信；显式 `pg_name` 仍选相应组。原因是原生 Sys 在存在 communicator 时忽略维度掩码，默认 world 会把独立 DP 实例内部的 TP 通信错误扩大。PostSim 静态操作已有显式组名，原行为保留。`congestion_unaware/main.cc` 在原子 `phase` 注入零耗时图后先按当前 tick 轮询一次，再恢复正常空闲推进，避免下一生成轮次凭空增加 1 ms idle 量子；没有补充固定延迟。ASTRA 已重新编译。

PostSim 侧改为原生 `Waiting`/图前缀/`pass`/`done` 的逐 rank 驱动，复用 LLMServingSim 的 Scheduler、批次 padding、trace/graph 和 MemoryModel。每个实例的 leader/end 控制器按真实 rank 组组织，TP 批次收齐本实例全部 rank 后退休，不给独立 DP 实例添加同步屏障；阶段结束保持同一 ASTRA 会话和时钟。普通 verl least-inflight 路由的随机平局使用任务 rollout.seed 作为可重复的仿真输入，不声明复现真实 Ray 到达顺序。此轮只支持独立稠密 DP/TP；EP 跨实例 barrier、PP、异步角色未接入。

CPU 原生检查覆盖两副本 TP2 的独立推进、变长请求完成、连续两轮和 KV 回收，并复核原单副本 GRPO 与分类通信配置；这些是机制验证，未新增真机精度结论。

`config_builder.py` 的 `collective_scope` 改为逐实例核对 TP 组，允许同一节点上的多个独立 TP2 副本继承原 TP2 分类曲线；任一副本的 TP 度数、PP/分离部署、跨实例 EP 范围或 endpoint 不匹配仍拒绝。未把双卡实测曲线扩展为四卡 collective，也未更改任何通信系数。

## 8. 2026-11-06：生成 Qwen3-MoE 与 engine DP/EP

以已确认的 BF16 Triton modular、均匀专家负载和默认 `allgather_reducescatter` 为参考实现，核对本地 vLLM 0.24 的 `Qwen3MoeSparseMoeBlock`、`MoEPrepareAndFinalizeNaiveDPEPModular` 及 `DPLBAsyncMPClient`。

- `serving/core/moe_execution.py` 接受外部算子成本，在原生通信边界内汇总 gate/routing、专家计算和输出复制。dispatch 分别搬运 BF16 hidden、FP32 top-k 权重、INT32 top-k 索引；沿用原生 ragged Ring 近似。DP1 无跨 DP dispatch，但保留输出复制及必要的 TP reduction；TP＋engine DP＋EP 保留内部序列切分和末端 TP AllGather。
- `config_builder.py` 补齐多个同构 engine DP 组的外层拓扑维度，TP/EP 掩码不跨独立 server；允许关闭 EP 的 MoE engine DP。`memory_model.py` 对该模式按全部专家的 `I/TP` 矩阵计驻留，开启 EP 时仍按 `E/EP` 个完整专家计费，gate 复制。`trace_generator.py` 的 DP rank 检查不再把关闭 EP 误判为越过专家组。
- PostSim 复用原生 Scheduler、DP padding、dummy batch 和共享图前缀来协调 wave；空成员参加必要通信，但不创造请求、输出 token 或 KV。请求先按 verl server 负载路由，再按 vLLM 内部 waiting/running 规则分配；当前同步边界统一到达，因此内部初始仅有 waiting 队列。稠密 engine DP 仍独立执行。

专家成本按 §17 的算子契约查询，未测族只存在于显式估算库；原生无外部 provider 的上游性能表路径保留。CPU 机制验证覆盖 EP、纯 TP、跨实例 AG/RS、空成员尾轮、独立 server 的通信维度及全部专家驻留，不代表真机性能已验证。

**通信估算入口：** `config_builder.py` 的原 TP2 分类参数范围检查也排除 engine DP 组，避免关闭 EP 时的跨实例 AG/RS 误用 TP2 曲线。PostSim 在选定的 `profiles/estimated` 入口读取独立 4/8 卡均匀域参数库，根据目标公共链路生成原生 `collective_links` 逐维数组；原 native Ring、消息字节和依赖不变，不新增网络算法。原双卡及独立 TP2 副本仍用旧校准参数，超范围的整套部署使用明确标记的估算族。CPU 检查通过 EP4/EP8 的实际 ASTRA 执行与原 TP2 回归；8 卡均匀域不代表本机 2×4 跨域物理拓扑。

## 9. 2026-11-06：SimAI 非均匀 AllToAll 输入

DAG 升为 `POSTSIM_DAG_V4`，每个通信节点可携带按组成员排列的 peer 字节矩阵；节点输入字节仍为本 rank 的行和，含本地部分。只修改 `Workload.cc`、`PostSimDag.cc/.hh`、`Sys.cc/.hh`、`SimCCL/src/mock/v2.30/MockNcclGroup.cc/.h` 与 `NcclFlowModel.cc`，没有新建网络模型。

- 矩阵按 collective 编号交给原 SimCCL，所有 rank 用最大行和作为共同 flow-cache key，生成同一组 flow ID；每个实际远端流使用对应 peer 字节数，不均匀化、不为零消息补字节。无矩阵的原生入口继续使用原均匀分发规则。
- 原 `NcclFlowModel` 按本地发送大小注册接收，只适合均匀消息。AllToAll 改为在 StreamInit 按实际入站流大小登记一次接收，支持只有接收的 rank；其他 collective 保留原行为。没有远端发送和接收的 rank 保留 DAG 开始/完成事件，以 0 ns 本地完成，不创建网络流。
- 已增量编译。FlowSim 与 ns-3 的真实 CPU 后端验证了四 rank 非均匀矩阵、self-only 成员、双 rank 单向消息/零输入接收者，以及原 AG/RS/AR、均匀 AllToAll 和独立子组依赖。CSV 流量逐 peer 核对一致；这些是执行机制验证，不是 MoE 通信精度结果。

## 10. 2026-11-06：Megatron 训练入口与配置校验边界

PostSim 新增真实 verl CPU 准备入口：保留 NVIDIA Bridge/Core 转换和 `RankGenerator`，从已解析的 DP/TP/EP 分组及 verl 微批规则展开稠密或 Qwen3-MoE 的前向、反向和分布式 Adam。MoE 使用原生 alltoall dispatcher、TP 内部序列切分、分组 GEMM；均匀专家概率仍按各来源实际 token 数形成非均匀 peer 字节矩阵。BF16 参数、FP32 梯度/主权重/优化器矩和主要激活独立记账。发布按 Bridge TP/EP 转换单元聚合和本卡 IPC 搬运，未套用 FSDP world 参数聚合；转换单元级分桶是明确近似。

CPU 配置转换需要延后 fused-permutation 的 TE 可用性检查：`megatron_bridge/patches/core_v0.18.0-configuration-only.patch` 只给 Core `TransformerConfig.__post_init__` 增加默认开启的 `validate_execution_dependencies`，关闭时跳过该执行库检查，形状和并行校验照常执行。补丁仅应用于独立 `verl_megatron_prepare` 环境。Bridge 的 `apply_overrides_and_finalize(configuration_only=True)` 显式传入此模式；真实执行默认仍检查依赖。目标使用 TE fused weight-gradient accumulation，CPU 无 TE 不再决定仿真目标的该开关。没有伪造 TE 模块，也没有证明目标运行环境已具备执行库。

真实 CPU 配置检查已覆盖稠密、Qwen3-MoE 和独立 PPO critic；原生 FlowSim 检查覆盖四 rank TP2/DP2、TP2/EP2、变长矩阵、两轮状态与权重发布。未运行 GPU，也不作为精度结论。当前实现明确要求 PP/CP=1、expert TP=TP、常驻 BF16、FP32 Adam、默认非重叠 DP 同步；不支持的执行变体直接报错。八 rank 上小于组大小的原生 Ring 标量 AllReduce 仍是后端限制，未篡改逻辑字节以绕过。

**冻结视觉扩展：** Bridge 的 Qwen3-VL provider 将 `configuration_only` 所用的执行依赖校验参数转交基类，真实执行默认不变。CPU 准备使用真实视觉 meta 参数、Bridge TP 映射和冻结配置；视觉与投影只驻留 BF16 权重，不创建梯度、主权重或 Adam 状态。训练图接入视觉前向、TP 通信和语言 DeepStack，重计算只重做语言层；输出持有到微批结束，消费者有显式状态依赖。内部 SP 后按实际 packed 位置统计局部视觉 token。naive 发布仍按真实默认路径导出全部权重。

官方 Qwen3-VL-8B 视觉参数在 TP1/2/4 下的 meta 字节数与组件布局完全一致；小型四 rank 的两轮冻结状态、必要前向、训练与发布已通过原生 FlowSim 检查。新视觉成本来自显式估算库，尚无真机精度结论。

独立 VLM critic 已补齐，真实嵌套价值头和权重加载改动见 §13；文本 PPO 保持原路径。


## 11. 2026-11-06：Qwen3-VL 生成视觉前端与缓存

LLMServingSim 的 `profiler/models/qwen3.yaml` 接受真实 `qwen3_vl_text` 配置；语言部分继续使用原生 Qwen3 图，不把完整视觉模型伪装成稠密语言模型。`trace_generator.py` 在媒体首次进入预填充时插入 patch、位置编码、视觉层、merger 和 DeepStack 前向及真实 TP AllReduce，之后按语言层顺序加入 DeepStack 相加和清理；GPU 成本来自独立组件估算库。视觉矩阵按真实 TP 维度切分，复制算子保留完整工作量，不将整个视觉调用简单除以 TP。

`scheduler.py` 增加可选编码器准入钩子，按照媒体 token spans、编码器计算预算和缓存预算决定分块边界。PostSim 对同请求只执行一次媒体编码，跨预填充分块保留输出，最后一个媒体 span 消费后释放；抢占时释放缓存。不同请求不复用视觉缓存。`memory_model.py` 分别接收视觉参数与非权重静态缓冲，KV 预算扣除二者；动态编码输出和主要工作区独立记账，不混入权重发布。无视觉输入的原生调度与图生成保持原路径。

CPU 原生后端检查覆盖两请求、两轮、视频多 span、受限编码器缓存下的部分调度、TP2 视觉通信、DeepStack 顺序和状态释放；生成、通信和原 GRPO 定向回归通过。预算来自真实 vLLM CPU 配置准备，成本为显式结构估算，尚无该视觉路径的真机精度结论；主要工作区以调用批次结束为释放边界，不模拟逐算子分配器。

**冻结与发布边界：** 冻结只关闭视觉参数梯度，不改变原生完整权重导出。verl `engine/fsdp/transformer_impl.py::get_per_tensor_param` 仍遍历完整 `state_dict`；vLLM `GPUWorker.load_model` 将语言和视觉参数放入同一 weights 内存池，`sleep(level=2)` 仅备份注册 buffer，allocator 丢弃参数内容，唤醒不恢复未备份权重。因此本轮保留视觉完整发布，没有增加冻结权重缓存优化。`publication.Qwen3TPWeightLayout` 补齐与 vLLM/Bridge 共用的视觉 TP 形状规则：Q/K/V 分别切头、fc1 列切、输出投影及 fc2 权重行切，其他偏置、归一化、patch 和位置参数复制。真实 HF meta 参数核对 TP1/2/4，TP2 整模型 BF16 每卡权重为 8,772,089,712 B，与生成侧严格一致。

DeepStack 等 weights 池内的非参数静态缓冲仍单独计量，但随二级休眠释放，并在 weights 唤醒时恢复容量；不计入参数发布的复制字节。注册 buffer 的恢复与临时 DeepStack 内容准备保持原生边界，不把静态容量保留误作视觉参数保留。两轮 CPU 原生发布/休眠回归检查其释放和重新绑定。


## 12. 2026-11-06：verl FSDP2 的 Qwen3-VL 冻结执行

原生配置已有 `actor.freeze_vision_tower`，但 FSDP2 引擎未接收和执行该开关。本次修改四个文件：`workers/config/engine.py` 给 FSDP 引擎增加同名字段；`workers/engine_workers.py` 将 actor 开关传入引擎；`workers/engine/fsdp/utils.py` 提供冻结整个 `model.visual` 的实际操作；`workers/engine/fsdp/transformer_impl.py` 在 FSDP 包裹前调用。冻结包括 patch、视觉层、最终 merger 和 DeepStack merger；没有修改视觉算子、优化器算法或权重发布。

PostSim CPU 元数据复用同一冻结操作，保留真实视觉 FSDP 包裹单元。冻结参数仍占主参数存储并参与前向聚合，只有可训练语言参数计入梯度和 AdamW；视觉前向、特征注入及存储生命周期按微批接入。reference 保持原生 `forward_only` 路径，不继承 actor 开关，也不执行反向或优化器。VLM PPO 使用独立多模态 critic，实际价值模型及冻结执行见 §13；稠密 critic 不能直接消费视觉 actor 的媒体负载。

完整 Qwen3-VL-8B 的四 rank CPU 元数据和分批已通过：冻结 576,388,336 个视觉参数，普通算子成本键无缺项；组件成本来自明确选定的结构估算库。定向存储、原生两轮 PPO 回归通过。未运行 GPU 或加载权重，不构成视觉后训练精度验证。

## 13. 2026-11-06：独立 Qwen3-VL critic

**FSDP2：** 新增 `verl/models/transformers/qwen3_vl_value.py`，使用真实 Qwen3-VL 骨干和标量 `score`，不保留 LM 词表头。`utils/model.py::load_valuehead_model` 选择该实现；`trainer/config/engine/fsdp.yaml` 暴露 `freeze_vision_tower`，actor/critic 分别设置。wrapper 保持 verl 所需输出、packed position 和无 padding mask 的调用语义。PostSim 的 CPU/meta 准备直接使用同一类。

**Megatron：** Bridge `training/utils/train_utils.py` 的原生价值头 hook 及 verl `models/mcore/bridge.py` 的已有 hook 对 Qwen3-VL 替换实际 `language_model.output_layer`；普通语言模型仍使用根输出头。verl `workers/engine/megatron/transformer_impl.py` 的 HF 加载只放行对应标量头的形状差异。Bridge 的 LoRA/Transformer Engine 日志依赖延后到实际调用，CPU 可验证同一个价值头逻辑；真实训练执行不绕过这些库。

核对范围：真实 FSDP CPU 小模型加载、图像/视频及 packed 输入前后向，视觉无梯度而语言/价值头有梯度；真实 Bridge 头替换、输出及反向。官方 8B 结构的 FSDP2 与 Megatron 各通过两轮原生后端 PPO 仿真，分别维护 actor/critic 状态，保留完整 actor 权重发布。未执行真实 GPU VLM PPO，不作为性能或训练正确性全面验证。

固定 iVideoGPT 规划、CPU processor 估算与像素搬运在 PostSim 上层完成，复用现有 SimAI 传输/状态接口和 LLMServingSim 调度，不修改 iVideoGPT 的数值执行代码，也不增加网络后端。


## 14. 2026-11-06：共同物理拓扑图与八 rank 小消息

- **LLMServingSim/ASTRA：** `config_builder.py` 将共同 `physical_network` 节点、链路和逻辑 rank 映射写入网络配置。新增 `PhysicalNetwork.hh/.cc`，在 `CongestionUnawareNetworkApi::sim_send` 查询实际端点路径；`main.cc` 负责初始化。路由沿 SimAI 的最短跳规则，GPU 不中转，同跳优先 NVSwitch，仍有多路径则拒绝。消息时间保留原无拥塞直通近似：路径传播之和加消息字节除以瓶颈带宽；endpoint 和局部归约仍走原 Sys/MemBus，不重复计费。TP/DP 维度仅用于原集合通信展开，没有新增物理域解析层。完整物理图不再依赖均匀链路默认值；构图用的逻辑占位不参与计时，原生接口拒绝依赖维度带宽的 OfflineGreedy 调度。TP2 分类曲线仅映射到适用的直连边，其他组使用独立库的逐边系数。
- **SimAI/SimCCL：** `MockNcclGroup.cc::genAllReduceRingFlowModels` 对原始字节数小于 rank 数的消息使用完整载荷的归约链与广播链，保留原环邻居；不把消息补大，也不修改大消息分块。`NcclFlowModel.cc/.hh` 对该路径按实际入站流登记接收，和已有非均匀 AllToAll 共用。八 rank 的 4 字节消息产生 14 个 4 字节流，由原生 FlowSim/ns-3 执行。这是明确的小消息算法近似，未声称复现 NCCL 的完整算法选择。

CPU 原生检查覆盖原两卡普通及分类参数的等价结果、跨交换节点路径、物理 rank 映射、路由歧义拒绝；FlowSim/ns-3 的 2/4/8 rank 小消息全部完成，原 8 B/64 KiB 对照保持不变。新后端已重新编译。`common.h::SetupNetwork` 和 `entry.h` 仅在 ns-3 模式执行交换机 ECN 阈值检查及配置，解除 FlowSim 对未使用的包级参数的依赖；拓扑、路由和实际流执行保留。示例八卡桥接边使用工程规格，切换 ns-3 前须补相应交换链路的 ECN 配置；本次未做 GPU 测量或新增通信精度声明。


完整官方 Qwen3-30B-A3B 的八 rank 两轮 CPU 仿真通过：训练 TP2/EP4、生成 TP2/engine-DP4/EP8，两次发布完成真实跨域流和原始 4 B 全组屏障；最终版本为 2、KV 使用块为 0，主要对象容量准入通过。公开任务与硬件图在 `configs/`，不把该工程检查作为真机精度结果。


## 15. 2026-11-07：扩展收尾的运行时核查

critic warmup 的支持在 PostSim 的 CPU 准备与工作流中实现，未修改 verl 的更新判定：保留其从 1 开始的 global step 比较及同步逐轮发布。该次核查时，Megatron 与 FSDP2 准备入口均拒绝尚未接入的神经奖励模型；这项限制已由 §16 的冻结奖励模型接入替代。规则评分与优势的共同预设在各自阶段执行；该次核查没有新增后端模型、GPU 测量或精度结论。

官方 MoE actor＋稠密 critic 的公开任务已完成八 rank 两轮 PPO 原生 CPU 仿真，独立版本、发布、KV 释放与主要容量检查通过；未增加新的后端执行机制或实测成本。

## 16. 2026-11-07：冻结奖励模型的原生 pooling 与多模态评分

**LLMServingSim：** `serving/core/{request,scheduler,trace_generator,memory_model}.py` 增加 `postsim_task=classify` 的完整预填充路径。每个请求完成输入后执行一次 LAST token pooling、BF16→FP32 转换和各 TP rank 复制的无偏置 FP32 标量头；不执行 LM 词表投影、decode 或 sampler，也不伪造生成 token。骨干继续使用原生 TP、分块预填充和因果 KV 池，按原有准入与释放规则执行；视觉前端沿用已接通的视觉 TP 与编码器预算。新增成本暂为显式估算，未形成新的真机精度结论。

**verl：** `experimental/reward_loop/reward_loop.py` 修复 vLLM 判别式奖励将媒体丢成纯文本的问题：保留 prompt 和 assistant 回答，通过原生 chat classification `messages` 传递图片与视频。图片复用现有处理及 `image_url` 编码；原视频 URL 保留，本地视频使用原字节的 data URL，内存帧序列使用 `video/jpeg` 协议并保留 fps、帧索引和总帧数。当前 vLLM 的视频元数据为请求级，因此同请求内冲突的内存视频元数据，以及原视频 URL 与内存帧序列混用，均明确拒绝；这不限制单段 iVideoGPT 预测帧的既定规划路径。纯文本评分保留原生 `input` 接口。

奖励模型的共池驻留、权重 CPU 备份/恢复、KV 释放及与训练阶段的依赖由 PostSim 上层组织；未修改 verl/vLLM 的 sleep、wake 或 allocator 实现，未为冻结奖励模型添加训练或权重发布。

## 17. 2026-11-07：MoE 算子成本契约

**生成：** `serving/core/moe_execution.py` 的外部 provider 路径按原生布局推导 gathered token 数和每个本地专家的 assignment 数，保留 BALANCED 的专家激活近似，逐 rank 分配总量时不重复向上取整。PostSim 的 `moe_costs.py` 展开 gate GEMM、top-k、索引排序/重映射、Triton GEMM1、SiLU×Mul、Triton GEMM2、本地 top-k 求和和输出复制；逐算子查询公共成本库后，在原通信边界内求和。已删除旧聚合成本族，成本键只含局部形状、全局/本地专家数及实际计数，不含模型名、硬件名或 EP 度数。

激活和 `moe_sum` 处理完整 gathered `M×k`；GEMM 保留本地 padding 和远端输出写零，路由权重乘法只在 GEMM2 计一次。无映射且 `M×k×4≤E` 时按真实标量填充分支计费，不查询排序成本；其 GEMM 每 assignment 单独占一个 padded block。默认 tile 规则取自本地 vLLM 0.24 BF16 参考实现，未使用目标专属调优表。DP1 的输出复制并入原专家提交槽，发生于外层 TP reduction 之前；DP>1 在 ReduceScatter 后复制，原有主机提交和资源/通信模型不变。

**训练：** PostSim 的 Megatron 展开区分 `(tokens, experts, top_k, hidden)` 的 token permute/unpermute，以及 `(assignments, hidden, chunks)` 的专家 chunk sort。后者携带含零项的实际 chunk 长度，参考实现搬动 token 与一列 FP32 概率，正反向排序复用该族；TE grouped GEMM 的三种矩阵方向独立。此项属于 PostSim 输入展开与成本规则调整，未修改上游 Megatron dispatcher。

采集准备位于研究目录 `.artifacts/cost_collection/`，分别调用原生算子；LLMServingSim 上游 `NativeExpertRegion` 保留为其自身 profiler 的组件接口，PostSim 正式路径不读取其整段成本。算子合同与原生多 rank MoE 定向 CPU 回归通过；尚未补测 GPU，也没有新增精度结论。

## 18. 2026-11-07：世界模型改为算子图

本项修改 PostSim 的工作展开与成本接线，不修改 LLMServingSim/SimAI 的执行内核。iVideoGPT 从任务读取官方 Transformer、视频 tokenizer 和动作条件结构；AR 直接调用 LLMServingSim 原生 Llama trace，codec 按官方结构补齐卷积、归一化、空间 attention、量化和解码算子。两者合成普通 Operation 阶段图，经现有 SimAI 接口执行，保留主机提交、共享搬运和副本并行。

删除世界模型整调用/整阶段成本入口及文件，公共算子库按真实 dtype/形状查询；新增 PyTorch 算子族使用 `torch/` 实现命名，缺少实测的项仅在显式估算库启用。逐帧重新 prefill 和 KV、FP32 常驻/BF16 autocast、主要中间张量及像素传递均保留。官方整调用采集改为独立验证，不再可导入运行时预测库。本轮不新增 GPU 数据或精度结论。

## 19. 2026-11-10：verl 同进程角色的 Megatron 并行状态

`verl/workers/engine/megatron/transformer_impl.py` 原先在任一角色初始化 MPU 后直接复用，导致独立 critic EP1 覆盖 MoE actor/reference 的 EP2。新增 `parallel_context.py`，按实际 TP/PP/CP/EP/ETP 配置缓存通信组及其 rank、缓冲状态；相同布局复用，不销毁其他角色的组。构建、训练/前向、优化器、状态搬移、checkpoint 和惰性权重导出入口激活所属布局。保留原模型、批量、精度、并行配置及正常同步顺序，不引入异步角色并发支持。

定向检查位于 `.artifacts/native_collection/remote_gpu1/environment/check_megatron_context.py`：真实四进程CPU/Gloo验证critic EP1、actor/reference EP2、角色切换、组复用、独立内存缓冲和逐项权重导出的状态隔离。随后M05的四卡真机3次六轮计时与1次三轮观测均完成，原生步数、请求数和角色调用完整性检查通过；观测中actor/reference每rank BF16参数16049401856字节，恢复约80.25亿参数的预期分片规模。原失败记录保留；这验证本配置完整执行，指标精度与容量临界仍需独立分析。

## 20. 2026-11-11：远程 H200 SXM 的生成硬件输入

新增 `llmservingsim/profiler/perf/NVIDIA H200/hardware.yaml`，供本轮远程 H200 真机配对仿真读取公开 NVSwitch 端口规格及上游传播延迟近似；物理图按每 GPU 单向 450 GB/s 端口连接共享交换节点。没有复用本地 H200 NVL NV6 两卡有效带宽或分类 collective 曲线，也未根据本轮整程误差拟合参数。计算峰值、容量与主机路径由各实验的硬件 JSON 提供；本项仅新增硬件配置，没有修改后端算法。

## 21. 2026-11-10：ReaL 嵌套模型配置的等价校验

`realhf/realhf/impl/model/comm/param_realloc.py::_derive_reparallelize_comm_plan` 原先将目标配置经 `dataclasses.asdict` 转成字典，却直接与源配置的属性比较；MoE 的嵌套 `ReaLMoEConfig` 因类型不同而把相同配置判为不一致。现在两侧均转换为字典后比较，保留原有 `is_critic` 例外。仅修复配置校验，不增加 EP 拓扑、重分片算法或状态执行模型。论文 baseline 使用目标 EP 有效层输入和局部分片容量，仍保留 ReaL 原生 DP/TP 重分片近似。
