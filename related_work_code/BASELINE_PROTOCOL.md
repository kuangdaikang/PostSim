# Baseline 仿真与精度对比约定

当前实验入口为 [DAC2027 驱动](../../.artifacts/paper_experiments/baselines/README.md)，结果见[对比报告](../../.artifacts/experiments/dac2027/baselines/comparison.md)。使用 ReaL 和纯 SimAI＋LLMServingSim 两条 baseline；RLinf 不参与对照。

## 1. 输入与建模边界

允许使用正式算子库、目标硬件和模型/任务配置，合成工具原本接受的性能输入；允许配置适配及已有功能的正确性修复。**不移植 PostSim 调度、状态时间线或 CPU/VMM 预设，不用真机后训练记录中的耗时或 PostSim 预测补差，不外加工具未覆盖的后训练阶段。**

规范化配置只提供结构、dtype、并行、分批与本次样本长度。真机耗时只用于仿真完成后的误差计算。缺少层内提交成本时，允许使用明确、通用且事先固定的经验公式恢复原生输入口径；不按模型、角色或验证误差择系数，不用后训练记录校准该公式。

## 2. 三个原生工具的成本口径

| 工具 | 原生性能输入 | 当前合成方式 |
|---|---|---|
| ReaL | 单层 forward/backward/step 的 CPU 墙钟，结束前同步 GPU | 设备算子、串行通信/搬运，加通用提交经验式，合成层墙钟 |
| SimAI/AIOB | CUDA 事件包围局部计算组件的 elapsed | 算子设备成本，加组件窗口内部的实际调用提交空档；视图不独立计费，窗口外管理和整层墙钟不进入输入 |
| LLMServingSim | CUDA 活动成本 | 正式算子库转换为原生 CSV；不补 CPU 墙钟 |

不能将三个工具的性能表都视作同一种时间，也不能统一添加一个 CPU 补偿。正式算子库主要是 CUDA Graph 中的设备服务时间，ReaL 的层墙钟合成需要显式处理提交与计算的重叠。

## 3. ReaL：有效层输入与原生执行计划

调用原生层/RPC 公式、DP/TP 参数重排 planner 和 C++ 调度器。FSDP2、Megatron、GRPO/PPO 共用同一输入合成路径，按实际微批展开算术后，先在具体层/phase 内合成成本，再折叠为 embedding、decoder、head 输入；每个 minibatch 的优化器只计一次，decoder 重算归入 backward。

**经验提交模型。** 每次实现级调用固定 15 μs，跨硬件/模型共用。依据已有独立 ready-input CPU 微基准作工程取整：80个GEMM形状键的中位为13.00 μs、均值14.70 μs；全部291个形状键按实现调用数归一后为12.26 μs/次。证据见[提交预算依据](../../.artifacts/experiments/dac2027/baselines/submission_evidence/README.md)。它不是逐算子CPU表，也不来自真机后训练角色耗时、整程误差或PostSim预设。对局部层调用依次递推 `CPU += 提交预算; GPU = max(GPU, CPU) + 设备成本`，最终完成时间作为层输入；层边界同步不再额外加一段 GPU 等待。明确的逐张量循环按调用数，纯逻辑标记不计服务。

低层 grouped GEMM 基准已经包含整组专家的 GPU 工作，设备总成本只计一次。训练TE的默认多stream cuBLAS路径实际逐非空GEMM提交，因此三类`grouped_gemm_nt/nn/tn`按成本形状中的非空GEMM数计入既定15 μs提交预算，并保留CPU提交与设备工作的重叠。GroupedLinear 的视图、同dtype检查和参数组织仍不另收费；不新增轻量CPU系数，不按真机耗时或目标误差调节。输入版本为`real_layer_wall_v7`，全量重跑已完成，现有ReaL结果已由用户确认固定；不随阶段组合输入调整而重算。

层内 collective 和 reference 搬运按目标字节量、参与设备及硬件带宽合成，保留既定串行近似，不引入预取或 PostSim DAG。生成保留原生固定批次、平均 prompt、最大输出长度和首 decode 重复近似；采用原生 plain head，不额外加入 sampler 或完整发布流程。

Megatron 输入保留 Bridge 输出的 FP32 logits、相应温度/熵/交叉熵与输出副本 dtype，以及语言/价值头的必要 BF16↔FP32 转换；成本使用已有算子族和精度缩放，不新加角色延迟或校准系数。

Megatron reference 按实际参数张量提供搬运输入，每次搬运仍使用既定带宽估计和15 μs普通提交预算；同步卸载调用在该次设备拷贝完成后才返回，非阻塞加载保留提交重叠。不接入 PostSim 的分配、管理或主机预设。路由元数据的设备到主机搬运也沿用此输入口径，控制/主机依赖节点不成为新的成本项。

容量输入按对象区分常驻/临时：FSDP 参数与暖轮 Adam 矩常驻，梯度仅更新期占用；生成常驻一份 BF16 权重，原生额外预算保留为临时空间。原生 activation/KV 启发式、静态汇总和 OOM 搜索惩罚保留，搜索分数与未惩罚耗时分开。容量估计超限不等于真机配置不可运行。

**MoE参数布局适配。** 按目标参数目录和实际持有GPU，将参数分成稠密族及专家族；每族分别提供完整形状、TP切分轴和源/目标物理rank映射，继续由原生DP/TP planner生成切片与广播计划。各族的原生成本先在同一rank相加，再取最大rank，不新增EP传输公式。同位置同切分的参数族不重排，非导出的词表padding不计入消息；原生逻辑TP切片近似保留，不模拟padding造成的内部边界差异。

原生C++执行接口增加参数布局标识与定向重排成本输入，使整体TP相同、专家归属不同的两套状态也触发原生同步事件。已有相同物理参数布局仍共享常驻统计，不同布局分别计入；同步事件自身不新增存储。M01–M05由此可以给出原生模型范围内的整轮耗时，仍不外加完整verl发布或CPU管理成本。布局输入版本为`native_parameter_families_v1`，未应用此适配的旧部分覆盖结果不再沿用。

## 4. 纯 SimAI＋LLMServingSim：独立训练与推理

使用独立 `simai_baseline/`、`llmservingsim_baseline/` 源码，不使用 PostSim 的扩展执行器。

- **训练：** 官方 SimAI Analytical。计算组件成本进入原生 fp/ig/wg 槽，保留前向、逆序反向、通信模型和效率表，读取 `_EndToEnd.csv` 的计算＋通信时间。AIOB将组件事件耗时用于前向与反向输入，因此按独立15 μs/实际调用恢复组件内部的提交空档：前向/重算沿用embedding、norm、QKV、attention、projection、dense/expert linear/activation、head映射；反向仅计已知Linear、grouped GEMM、Attention、RMSNorm和激活算子的实际入口。训练TE grouped GEMM按非空cuBLAS调用数计提交，整组GPU成本一次，视图和张量组织不另收费。各窗口重置局部CPU/GPU时钟；optimizer、分配/pack/copy、梯度累加、RoPE、residual及loss等仍为设备成本，不引入角色准备或整层等待。FSDP独立Q/K/V等实际调用只计一次，已分片计算不再除TP；Megatron保留TP/DP/EP组。代表rank按最终合成计算输入选择。输入版本为`native_aiob_component_window_v5`，后端仍仅保留已有同节点DP/DP_EP正确性修复。
- **生成：** 原版 LLMServingSim scheduler＋ASTRA，正式算子库转为原生CSV。per-sequence表的lm_head与sampler按1至`max_num_seqs`的每个整数并发数查询算子库，避免稀疏轴再次插值；导出缓存版本为4。原生插值、Graph padding、KV和通信不变。MoE按目标TP/DP/EP及专家归属合成原生gate/routing、experts、finalize三段输入，明确标为`synthetic_operator_database`，不伪称独立实测；输入加载器只区分合成与采集来源，原有执行与通信模型不变。eager/graph使用同一设备成本参考，不加入CPU或整角色补偿。MoE输入版本仍为`native_moe_component_operator_input_v1`。
- **整轮：** 只汇总生成、old-logprob/reference GPU 前向、actor 更新，以及 PPO 的 value/critic 更新。不加入 reference CPU 搬运、休眠、发布、控制准备或奖励/优势处理；原生未覆盖的神经奖励 pooling/head 明确缺失，不外补。

两条baseline都使用目标硬件规格，不将旧本地NVL的有效带宽直接套到远程SXM/NVSwitch。阶段组合的生成endpoint优先采用显式硬件输入，否则先读取独立`llmservingsim_baseline/profiler/perf/<GPU>/hardware.yaml`。远程H200的阶段组合保持10000 ns；PostSim自身本轮改为2500 ns，两者独立，ReaL不调用该生成endpoint。其他硬件及缺省行为保持原规则；固定结果保留各自实际运行参数。

原生 SimAI 无独立 TP×EP 通信组。路由计数的 TP×EP AllGather 在输入层组合为原有 TP AllGather、再 EP AllGather：每 rank 原始输入为 B，第二段输入为 TP×B，两段原生消息输入分别为 TP×B、TP×EP×B。该分解保留最终数据和传输量，耗时使用原生两级 collective 近似，不将 TP×EP 偷换成 EP/DP，也不引入新通信模型。主机就绪节点和主机搬运仍不进入组合基线。当前 Megatron 输入修订标识为`hf_tensor_publication_shared_host_endpoint10us_v3`；已有 Megatron 完成结果需匹配此标识。

## 5. 指标与结果维护

完整视觉/世界模型工作流不以语言部分替代整程结果；未完成适配与原生缺能力分开说明。ReaL 报告原生容量；组合显存仅在两工具都输出同口径峰值时取最大值。当前 SimAI Analytical 不输出训练显存峰值，因此组合显存不支持，也不以生成侧容量代替。

各方法使用相同配置、样本和真机轮次；timing、observe 分开。时间误差为 `(仿真−真机)/真机`，缺失部分和部分覆盖不写成完整整轮精度。适配误差、原生覆盖范围与真实运行波动分开分析。

固定配置与重跑授权由baseline自己的`baselines/result_policy.json`按方法分别管理，不继承PostSim的固定范围。ReaL和阶段组合全部现有结果均已确认固定。阶段组合38个H200配置的timing/observe共76项已完成，52成功、24原范围不支持，标识为`stage_component_v5_profilegrid4_endpoint10000ns_20261115`；三项跨硬件配置不在该baseline范围。后续PostSim缩放或W组修正不重算这两条baseline。

**每个配置/模式只保留最新结果。** 获授权的输入变化须重新合成并执行，不能仅因`result.json`存在而跳过。结果记录`input_contract_version`，ReaL的MoE另记录`moe_reallocation_version`；用户固定的结果优先保持，未经明确授权不因共享输入版本变化重跑。新结果完成后替换原目录并删除旧输出；源算子测量及真机验证数据不在此清理范围。
