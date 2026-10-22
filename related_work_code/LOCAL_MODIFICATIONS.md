# 本地模型与后端改动

更新日期：2026-10-22。下载基线见 [VENDORED_SOURCES](VENDORED_SOURCES.md)；后端源码与核心模块分开迭代，由同一 PostSim 仓库管理。下面记录目的、接口和已验证范围。

**2026-10-22 目录与版本管理调整：** `related_work_code` 移入 PostSim，仅将 SimAI、LLMServingSim、verl 及已初始化依赖纳入普通源码快照。原 `.git`/`.gitmodules` 备份到工作区 `.artifacts/source_git_metadata/20261022_postsim_vendor/`，保留上游许可证及基线版本。更新调用路径、verl editable 安装入口、原生构建软链接和生成的 CMake 缓存路径；没有改变后端算法或重新测量成本。其他参考源码、构建输出及历史调研不纳入提交。

## 1. SimAI：保留原生模型，增加事件协同

基线 `a57d765`；SimCCL 与 ns-3 使用固定子模块版本。原训练前端保留，新增 FSDP2 DAG 入口；计算等待、算法/协议、流与网络时间继续交给原生内核。

| 文件 | 最小修改与原因 |
|---|---|
| [PostSimEvents.hh](simai/astra-sim-alibabacloud/astra-sim/workload/PostSimEvents.hh) | 新增可选开始/完成/rank 结束通知；确认后继续原调度，不计入仿真时间 |
| [PostSimDag.cc](simai/astra-sim-alibabacloud/astra-sim/workload/PostSimDag.cc)、[PostSimDag.hh](simai/astra-sim-alibabacloud/astra-sim/workload/PostSimDag.hh)、[Sys.cc](simai/astra-sim-alibabacloud/astra-sim/system/Sys.cc) | 新增显式依赖入口，沿用原事件队列和 collective；以序号绑定 world/DP 上下文，AG 本地输入转总字节；保留 0ns 状态节点，新增独立 host 槽承载主要切换等待，不占用 GPU 计算槽 |
| [Layer.cc](simai/astra-sim-alibabacloud/astra-sim/workload/Layer.cc)、[Layer.hh](simai/astra-sim-alibabacloud/astra-sim/workload/Layer.hh) | 在计算 getter 和已有通信数据集的生命周期处通知；保存通信任务 ID，完成采用原生 process_time 之后的可消费边界 |
| [Workload.cc](simai/astra-sim-alibabacloud/astra-sim/workload/Workload.cc)、[Workload.hh](simai/astra-sim-alibabacloud/astra-sim/workload/Workload.hh) | 保留原遍历及通知；识别 `POSTSIM_DAG_V1/V2` 后委托新前端，不强套 Megatron 模板 |
| [AstraSimNetwork.cc](simai/astra-sim-alibabacloud/astra-sim/network_frontend/ns3/AstraSimNetwork.cc) | 最终完成时间与单逻辑分区；尊重已有 `AS_LOG_NAME`，日志写入本次目录 |
| [entry.h](simai/astra-sim-alibabacloud/astra-sim/network_frontend/ns3/entry.h) | 内部延迟表已是 ns，去掉额外 ×1000，改用显式 `NanoSeconds`；`AS_SEND_LAT` 按公开接口保留 us，先转 ns 一次 |
| [MockNcclGroup.cc](simai/SimCCL/src/mock/v2.30/MockNcclGroup.cc) | Ring AllReduce 只保留能承载非零分块的通道，修复四 rank/4 字节归约生成空流的问题，不放大负载字节 |
| [qbb-net-device.cc](simai/ns-3-alibabacloud/simulation/src/point-to-point/model/qbb-net-device.cc)、[rdma-hw.cc](simai/ns-3-alibabacloud/simulation/src/point-to-point/model/rdma-hw.cc) | 用 UDP 类型识别数据包，修复极小包漏通知；仅最后有效载荷发送后通知 flow 完成，修复多包过早完成 |
| [SimAI 适配器](../src/postsim/backends/simai.py)、[DAG 后端](../src/postsim/backends/simai_dag.py)、[同步协调](../src/postsim/backends/synchronous.py) | 原生 IPC 与 DAG 转换，训练/前向/sleep/发布路由、节点事件及同步时间偏移；复用原角色和账本，不重跑计算/通信 |

`POSTSIM_NATIVE_EVENTS=1` 启用确认通知，`POSTSIM_NATIVE_SINGLE_LP=1` 选用原生 MTP 的单逻辑分区配置；未设置时保留原入口。适配器使用一个 CPU 仿真线程。自动分区即使仅一个线程仍可能乱序输出事件，因此交互路径显式采用单分区；这不意味着所有配置下两种分区方式逐流数值必然相同。

**保留与扩展边界：** 原 workload 和 SimCCL/ns-3 执行保留；SimCCL/ns-3 子模块仅做上表三文件的必要修复。原入口已核对四虚拟 rank 的 TP=2/DP=2；新 DAG 使用 world/DP 组，每 rank 一计算/一通信/一 host 槽，支持多次更新与状态边界。少于 rank 数的 AllReduce 字节输入明确拒绝；更小粒度消息、其他并行模式和实际流仍需按需扩展，不能泛化为全部验证完成。

构建（项目根目录；源码链接到原目录，后续可增量编译）：

```bash
git -C related_work_code/simai submodule update --init --depth 1 SimCCL ns-3-alibabacloud
python3 postsim/tools/build_simai_ns3.py --repository related_work_code/simai \
  --output .artifacts/builds/simai_ns3
nice -n 10 cmake --build .artifacts/builds/simai_ns3/cmake \
  --target scratch_AstraSimNetwork --parallel 2
```

初始化脚本要求新建输出目录；原生前端、SimCCL 及上述两个 ns-3 文件链接到源码，便于增量编译，其余 ns-3 为固定快照。构建只用两个低优先级任务，无需 GPU；Analytical 独立参照已重新编译并通过原检查。

**2026-10-18 单位核查：** [8 字节归约检查](../validation/postsim_simai_time_units.json)分别检查默认纳秒表和 `AS_SEND_LAT=123` 微秒覆盖。原代码把内部表再次 ×1000；改为显式 `NanoSeconds`，覆盖参数单独由 us 转 ns，保留公开约定。最初诊断将覆盖参数也解释为 ns，已纠正，最终记录同时保留两条路径。仅修复所下载基线，不修改算法或协议；历史性能数值保留原范围，不据此推断 SimAI 论文精度。

**主要切换成本扩展：** 仅在 `PostSimDag.cc/.hh` 增加 `host` 类型及忙闲标志，复用 `Workload_Wait` 定时，不占计算槽、不推进 collective 序号。重新编译后验证 host/GPU 可并行、依赖通信等待 host 完成，状态仍按节点提交。阶段缓冲模型也只生成聚合 host 成本，预算、池复用及性能表均在 PostSim；未修改 SimCCL/ns-3 算法或生成调度器。

**2026-10-21 共享主机传输：** `PostSimDag.cc/.hh` 增加 `transfer` 节点、每 rank 独立 copy 槽和 `POSTSIM_DAG_V2` 路径/资源输入，`Workload.cc` 及 Python `simai.py/simai_dag.py` 识别 V2。带宽使用原生 ns-3 时钟上的流体 max-min 公平共享，活动传输开始/结束时更新；最后完成通过零延迟事件返回 Sys，保留其清理和最终完成通知。V2 要求单逻辑分区，不修改 SimCCL 的 GPU collective 算法或 ns-3 包模型。链路延迟仅表示物理路径，未计逐参数 CPU/API、pageable staging 或 HBM 与计算竞争。新增四项 CPU/native 测试核对共享/独立路径、错峰分配、私有瓶颈以及完整 reference copy/cast/AG 的状态释放；原生训练与生成协同回归通过。未据此调整历史精度结果。

**2026-10-21 长延迟溢出修复：** 主要准备成本的局部诊断触发 2.392 s host 节点，原 `Sys::generate_time(int cycles)` 将 64 位纳秒 Tick 缩为 32 位，导致超过约 2.147 s 的延迟无法完成。仅将 `Sys.cc/.hh` 的该参数改为 `Tick`，沿用原时间换算与调度，未增加资源模型。新增长延迟回归修复前复现失败，修复后与既有 host/GPU 并行、通信依赖检查共 3 项通过。历史完整对照 15 张图的最大单节点延迟为 0.353 s，未触及该边界，不能用此次错误解释其精度差额；失败诊断已单独保留，见[本轮记录](../../.artifacts/experiments/verl_calibration/major_prepare_calibration_20261021/summary.json)。

**2026-10-20 前向提交/就绪对照：** 本轮无新增第三方源码修改或后端重编译。PostSim 的 [forward_host.py](../src/postsim/forward_host.py)复用已有 host 槽与原生依赖，接受可选 `role_models.forward_host_costs`，仅扩展 old-logprob；GPU/通信成本与状态保持不变。[297 条独立 CPU 成本](../profiles/qwen3_h200/forward_host_costs_v1.json)仅精确覆盖两个暖轮，不做 GPU 式缩放。局部 A/B 及同成本就绪边消融已完成，见 [历史开发说明](../validation/历史开发说明.md#首轮成本校准与真实对照)；整程低估 49.1% 的结果未改报。最新完整回归 66 项中 63 通过、3 项可选环境跳过。

**早期接入验证：** [Qwen3/H200 记录](../validation/postsim_qwen3_h200_grpo.json)以匹配模型和计算表完成八阶段、一轮两次优化器更新及 V2 发布；47 项回归中 46 通过、1 项可选 GPU 测量跳过，实际 verl CPU/Gloo 已启用。激活/缓冲采用主要张量预算，通信参数未完成 H200 校准；这不是端到端精度结论。此前[发布检查](../validation/postsim_publication.json)、[DAG 检查](../validation/postsim_simai_fsdp2_dag.json)保留历史范围，原入口检查继续通过。

**移除旧接法：** 自加的 PostSimGraph 导出器、Layer 导出钩子、Analytical 导出入口和 Python 图转换已删除；Analytical 入口恢复原源码。它们曾替换原 SimCCL 执行，不能代表完整接入。[旧验证](../validation/postsim_simai_shared.json)只对应旧版本，保留历史范围。

## 2. LLMServingSim：生成成本与原生节点协同

子模块基线 `d3d068f`。改动位于 [Workload.cc](llmservingsim/astra-sim/astra-sim/workload/Workload.cc)、[Workload.hh](llmservingsim/astra-sim/astra-sim/workload/Workload.hh) 和 [congestion_unaware/main.cc](llmservingsim/astra-sim/astra-sim/network_frontend/analytical/congestion_unaware/main.cc)：

- 用 `pg_name` 选择命名通信组，`phase` 在阶段边界同时载入各 rank 的新图。
- 标记节点开始/完成时通知上层，收到 `continue` 后继续原图；沿用 native 时间与图内依赖。
- 状态失败由 PostSim 终止会话并撤销在途预留，完成前缀保留。
- 本轮仅给 `skip_invalid` 的 0ns 节点补完成通知，保持原跳过逻辑；必要 CPU 记账可以保持 0ns，且不丢失状态完成边界。已增量重编译。

本轮生成侧的最小改动：

| 文件 | 修改与原因 |
|---|---|
| [utils.py](llmservingsim/serving/core/utils.py)、[trace_generator.py](llmservingsim/serving/core/trace_generator.py)、[hardware_defaults.py](llmservingsim/serving/core/hardware_defaults.py) | 增加可选外部模型/性能表根目录，缓存包含根目录；原路径继续作为默认。项目数据保存在 profiles，避免写入后端源码 |
| [cuda_timing.py](llmservingsim/profiler/core/hooks/cuda_timing.py) | 兼容 Torch 2.11 缺少 `activity_type`/原始 Python call 记录的接口：用 Chrome 类别识别原生 CUDA API、精确事件树映射线程，仍以原生 GPU 区间和关联 ID 计时；不把 CPU 耗时当 GPU 成本 |

**2026-10-21 可迁移生成成本：** `serving/core/trace_generator.py` 增加可选 `cost_provider`，在没有目标性能目录时由架构配置生成层栈，成本缺失明确报告，不跳过层；原批次调度、KV 与图依赖保留。`serving/__main__.py` 允许实例显式提供 `compute_capability`，不再必须查询目标 hardware.yaml。PostSim 的 `serving_costs.py` 将实际批次映射为局部工作量，与训练共用估算接口；以 H200 FA3 为参考实现估算目标，不要求目标实际库相同。sampler 依据 vLLM0.24 源码区分 <8 序列的 sort 与 ≥8 的 Triton 分支；新增多词表采集保留 GPU 活跃计时，CPU 墙钟不进成本。没有改变原生 collective、调度算法或默认测量行为。

原 profiler、调度、批次与内存模型保留。本机单卡/单层 dummy 采集 Qwen3-8B BF16 TP=1/2，表与范围见 [profiles](../profiles/README.md)；原生通信时延/带宽单独处理，未强行复用其他硬件拟合值。

**2026-10-19 采样成本校准：** 无新增后端源码修改。PostSim 的 `sampler_costs.py` 直接测 vLLM 原 Sampler，将 greedy/半词表的旧口径校正为实际 GRPO 采样参数及 TP gather 后完整词表；仅生成独立的 [sampler 校准表](../profiles/qwen3_h200/serving_range_sampler_v2/README.md)，原 dense/attention/lm_head 表不变，不新增采样或 CPU 同步模拟器。

**2026-10-20 配置接入修复：** 第三方模型源码未改。PostSim 的 [ASTRA 适配器](../src/postsim/backends/astra.py)现在随主网络配置复制并重定位 `collective_networks` 引用，修复按通信类型配置时丢失附属文件的问题；原生回归核对 AR 使用覆盖参数、AG 保留公共参数。H200 外部 cluster/profile 容量改用 CUDA 总量，通信性能参数暂不变，详见[复核记录](../../.artifacts/experiments/verl_calibration/backend_audit_20261020/summary.json)。

**同日空卡复测后：** 第三方源码继续保持不变。沿用后端已有 `_fit` 与 `collective_links`，将独立 TP2 AR/AG 测量形成[外部参数表](../profiles/qwen3_h200/nv6_tp2_collectives.json)并接入 PostSim 示例 cluster；训练通信与计算表不变。12 个原语和两暖轮生成复算完成，未新增大小分段或传输分支模型，残余误差及范围保留在表中。

当前使用 Congestion_Unaware；网络拥塞、任意在线任务注入与跨角色异步仍待扩展。此前范围见[节点记录](../validation/postsim_node_state.json)和[TP=2 记录](../validation/postsim_tp2_simai.json)。

## 3. verl：此前的 CPU 工作源适配

基线 v0.9.1。仅修改 [seqlen_balancing.py](verl/verl/utils/seqlen_balancing.py)：元数据 collective 的临时张量使用进程组支持的设备，使原分批函数可由 CPU/Gloo 核查；训练 GPU 路径继续使用其设备。该修改不等于已复现控制器的全局 balance/shuffle 规则。

新增运行时分解通过 PostSim 的 `verl_probe.py`/`verl_breakdown.py` 安装观测，不改 verl/vLLM 源码：记录主要缓存回收及 vLLM 休眠/唤醒，按需开启单轮 profiler；默认 `timing` 路径不变。装饰后的异步方法在实际 await 完成后记时，避免把协程创建时间误作执行时间。

**2026-10-19 校准轮询周期：** [trainer_base.py](verl/verl/trainer/ppo/v1/trainer_base.py) 的原生 ReplayBuffer 构造读取 `trainer.v1.sampler.poll_interval`，默认仍为 2.0 秒；自定义 sampler 的构造契约不变。用于短周期对照的 override 为 `++trainer.v1.sampler.poll_interval=0.01`。此前 `gen` 包含每次 2 秒的结果轮询，不能直接当作生成 GPU 耗时。PostSim 的 breakdown 探针每次 `sample` 结束仅写一条聚合记录，包含轮询次数、请求休眠量、实际等待和总耗时，不做逐次文件写入，不新增仿真控制器机制。轮询等待与 GPU 生成重叠，不能从 `gen` 直接减掉累计等待；短周期是新的合法运行配置，不能据此声称原 2 秒路径已经准确建模。

**2026-10-19 主机成本观测：** 未修改额外的第三方源码。PostSim 可选运行时探针以线程 CPU 时钟观察 FSDP hook、`item/bool/cpu`，保留原方法与同步语义；仅在显式启用 `POSTSIM_HOST_PROBE=1` 的 breakdown 模式安装。三轮原生检查及 12 项相关测试通过；观测不是仿真成本模型，未扩展 SimAI host 调度或资源机制。
