# 仿真输入

同步后训练保留两个 CLI 参数入口：**硬件配置**与**模型/任务描述**。硬件 JSON 的物理拓扑图同时传入两后端；生成侧 endpoint 和适用的分类通信校准参数仍由 LLMServingSim 公共 `hardware.yaml` 提供。因此两个入口不代表全部参数都存于这两个文件。

```bash
CUDA_VISIBLE_DEVICES= PYTHONPATH=src \
  ../.venvs/llmservingsim/bin/python -m postsim run \
  --hardware configs/hardware/h200_nvl_nv6_2gpu.json \
  --model configs/models/qwen3_8b_grpo.json \
  --output outputs/qwen3_8b_grpo
```

示例保留既有 H200 NV6 两卡参数与 Qwen3-8B 的三轮 GSM8K 输入，用于检查配置整合和历史诊断，不是新精度结果。启动时自动调用 verl 的 CPU/meta 准备路径，取得模型布局和实际微批，再执行仿真；整个过程不加载模型权重、不占用 GPU，也不启动 Ray 或 vLLM 引擎。

## 硬件配置

| 字段 | 含义 |
|---|---|
| `gpu_count`、`gpu` | 本次使用的卡数、各精度/执行路径算力、HBM带宽、可用显存、计算能力与统一 `execution_efficiency`；效率未指定时为1 |
| `cpu` | 主机内存容量、带宽和延迟 |
| `interconnect` | 两后端共用的GPU/交换节点和链路图；每条边的单向有效 B/s、传播 ns，及SimCCL策略/物理主机分组 |
| `simai.network` | 原生 ns-3 参数及原单位；文件名由框架生成 |
| `simai.network_backend` | 默认 `flowsim`，使用同一原生时钟和 SimCCL，以动态流共享替代逐包传输；设为 `ns3` 可使用包级路径。带宽、传播延迟仍来自 `interconnect`；不另拟合参数 |
| `simai.environment` | 显式原生通信覆盖；空对象使用固定的原生算法/协议系数，不继承 shell 的 `AS_*`、`SIMAI_*`、`NCCL_*` |
| `transfer_resources`、`transfer_paths` | CPU↔GPU 链路的 B/s、ns 及每个 rank 的资源路径 |

生成侧按 `gpu.name` 精确匹配 `related_work_code/llmservingsim/profiler/perf/<硬件名称>/hardware.yaml`。当前 [H200 NVL公共配置](<../related_work_code/llmservingsim/profiler/perf/NVIDIA H200 NVL/hardware.yaml>) 的 `defaults` 保存公共链路90 GB/s（转换为GiB/s）、25 ns、endpoint 1300 ns及AR/AG分类参数；其他硬件读取各自目录的配置，不沿用这些数值。PostSim 不重复写入分类校准值；后端把适用的曲线附到匹配直连边，其余通信按硬件图本身的边权执行。

完整物理图不要求另填均匀链路默认值。对应 `hardware.yaml` 可提供 endpoint 和已校准的分类曲线；没有校准时直接使用显式边权及后端公共服务预设，不回退到 H200 曲线。当前 H200 分类曲线限同域 TP2，继承时检查通信组、直连边和 endpoint，不能把未验证参数当作校准结果。逻辑维度的带宽/延迟仅为后端构图占位，不参与计时；物理图模式禁止依赖维度带宽的 OfflineGreedy 调度。

`interconnect` 使用 `nodes` 和 `links`：每条边给出双向各自的 `bandwidth_bytes_per_s` 与 `latency_ns`；GPU 不作为中转节点，交换节点没有计算 rank。两后端沿原生最短跳路由使用逐链路权重，不在 PostSim 解析物理域，也不平均跨域带宽；等长路径优先 NVSwitch，剩余多路径歧义明确拒绝。`gpus_per_server` 表示物理主机分组，不是 NVLink 域大小。生成的 TP/DP 维度仅用于集合通信展开。`gpu_count` 是总物理卡数；无规划时全部用于策略训练/生成，有规划时扣除独立世界模型卡。rollout TP 从任务的原生 verl 配置读取，副本数由策略资源池大小除以 TP 派生。

## 模型/任务描述

[短任务示例](models/qwen3_8b_grpo.json) 只保留结构引用、执行选项和本次负载引用，不再保存数千行参数布局与微批结果。

| 字段 | 含义 |
|---|---|
| `model_name`、`model_config` | actor 名称与标准 HF 模型结构 JSON；结构可以内嵌，也可用相对任务文件的路径引用 |
| `critic_model_name`、`critic_model_config` | PPO 独立 critic 的结构；由 verl 创建标量价值头，不使用 actor 的词表头 |
| `reward_model_name`、`reward_model_config` | 可选独立冻结奖励模型的名称及 HF 骨干结构；由原生 reward 配置启用，派生 LAST pooling 与 FP32 标量头 |
| `workload` | 本次样本组、prompt/output 长度及 epoch/minibatch 顺序；同样支持内嵌或相对路径 |
| `verl` | 原生配置的点路径覆盖，例如 `actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu`；其余继承仓库内 verl 的 `ppo_trainer` 默认配置 |
| `generation`、`sampling` | 生成预算、KV、CUDA Graph 与采样设置；训练准备涉及的 dtype、温度等自动同步到 verl，其余由生成后端读取，不在 `verl` 中重复填写 |
| `logprob_kernel` | 模拟的 log-prob 算子实现：`flash_cross_entropy` 或 `log_softmax_gather`，不随 CPU 准备环境的安装包变化 |
| `input_order` | 可选的样本顺序说明，不改变样本或分批 |
| `planning.world_model_ranks` | 可选的独立世界模型设备；策略使用前缀 rank，世界模型使用剩余后缀 rank，每个世界模型 rank 为一个单卡副本 |

每次运行用 Transformers 创建 meta 模型，读取真实参数和 verl 包裹规则，再用 CPU/Gloo 调用实际分批函数。**布局、各 rank 微批及必要前向自动生成，用户无需手写，也不需要提供 DAG。** PostSim 根据生成结果展开算子、通信和状态依赖；上游配置默认值随仓库内固定的 verl 版本管理。

当前工作负载仍显式提供各 epoch 的 minibatch 顺序，需设置 `actor.shuffle=false`。`ppo_mini_batch_size` 按 verl 口径填写 prompt 数，乘以 `rollout.n` 后等于一个 minibatch 的响应样本数；GRPO 示例为 `2 × 4 = 8`。生成 TP 显式使用 `actor_rollout_ref.rollout.tensor_model_parallel_size`，不再隐式等于整机卡数；PPO 四卡、TP2 对应两个生成副本。示例轨迹已经经过均衡，故 `trainer.balance_batch=false`，避免再次重排。

上述示例继续使用合置生成。稠密/MoE/VLM 及固定规划的策略任务可通过 `generation.deployment` 明确指定 P/D 的物理 rank、TP/EP 和各池运行参数，格式见 [PD 分离部署](../README.md#pd-分离部署)。PD 的实际生成与发布布局由该字段确定；不填写时保持原有布局与行为。现有实验输入未因该扩展更改。

[PPO 任务](models/qwen3_8b_ppo.json) 使用独立 Qwen3-8B critic、GAE 与正常同步顺序，actor/critic 分别准备微批及状态，共用资源池。该仓库示例复用既有样本长度，供配置和机制检查；PPO价值头及损失的主要算子已进入正式库。独立真机对照保存在工作区实验目录，不与此示例混为同一结果。四卡资源预算也不代表现有 TP2 生成通信曲线能直接用于 TP4；本例使用两个 TP2 副本。

`trainer.critic_warmup` 按原生 verl 的 global step（从 1 开始）解释；例如设为 2 时只跳过第一轮 actor 更新。必要前向、critic 更新和发布保留，预热轮发布同一 actor 版本。

配置读取与仿真能力分开：已接通稠密 FSDP2，以及 verl Megatron 稠密/MoE 的 DP/TP/EP；[Megatron GRPO 示例](models/qwen3_8b_megatron_grpo.json)保留真实 verl 参数。生成支持独立 DP/TP 和 MoE engine-DP/EP；副本按当前未完成请求数路由，同负载时随机选择，rollout.seed 固定平局选择，不代表重放真机 Ray 到达顺序。冻结 Qwen3-VL GRPO/PPO 的两条训练路径已完成整程机制检查，[VLM 示例](models/qwen3_vl_8b_grpo.json)采用固定媒体形状；独立视觉 critic 与固定 iVideoGPT 规划已接通。DPO、full_determinism 哈希路由与异步不在范围。

VLM 工作负载增加 `media`：媒体类型、`grid_thw` 及其在 prompt 中的 `token_spans`，不输入真实像素。`processor` 可指定本地官方 tokenizer/processor 元数据目录；vLLM 在 CPU 上计算原生编码器预算，不加载模型权重。生成保持默认视觉 TP，训练冻结范围包括视觉编码器及 merger/投影；前端与融合按实际网格和局部形状展开算子，共用公共成本库，不输入整前端耗时。

推理输入在每次调用入口统一上传到路由选定的 TP ranks：FP32 pixels 与 int64 grid 搬运后转换为 BF16，保留至本次调用完成。搬运使用硬件共享链路，转换读取公共算子库。这一近似省去了逐调度批的上传回调，但会提前占用输入显存，并忽略上传与本次推理计算的重叠。同一次调用内各副本共用入口准备屏障；上传和转换本身只占实际接收 ranks 的资源。

## 神经奖励模型

[文本 GRPO](models/qwen3_8b_grpo_reward.json) 和 [VLM PPO](models/qwen3_vl_8b_ppo_reward.json) 示例使用独立冻结的 Qwen3-8B/Qwen3-VL-8B 骨干及标量奖励头；这是性能结构描述，不表示已有训练好的 reward checkpoint。通过 `reward.reward_model.enable` 及原生 `reward.reward_model.rollout` 指定 vLLM、TP/DP 和显存预算，评分与策略共用 GPU 池，按正常 verl sync 顺序执行。

评分读取 prompt＋response 的总长度，原生分块 prefill 后只对最后一个 token 池化、转换并执行 FP32 标量头，不产生 decode、词表头或采样。保留独立 KV 池和一级休眠：每次评分前从 CPU 恢复权重及 KV，结束后备份权重回 CPU 并释放 KV。奖励模型不训练、不参与 actor 发布；评分请求和搬运在报告单列。输入不需要奖励数值，也不模拟文本内容引起的重分词差异。

VLM 奖励模型沿用 actor 的官方 processor 元数据；离线环境可在任务中将 `processor` 指向已下载目录，例如 `../.cache/model_configs/Qwen3-VL-8B-Instruct`（路径相对任务文件，应按实际位置填写）。默认使用官方模型标识取得元数据，不以奖励组件的逻辑名称下载 checkpoint。示例显式保留奖励 KV 预算，不会为避免容量失败而静默缩减。

默认读取 `profiles/cost_database.json`；PPO、MoE、视觉和视频的主要算子已补测。只有缺测实现或需要显式通信工程系数时，才通过 `--cost-database profiles/estimated/cost_database.json` 启用估算，匹配到正式实测族仍优先使用正式数据。该入口也提供逐链路通信估算系数；不把 H200 TP2 分类曲线直接用于更大通信组。`hardware/h200_nvl_8gpu_graph_example.json` 展示两组四卡直连与交换节点之间的桥接边，其中跨域规格是明确的工程示例，不能作为本机精度对照。

## VLM PPO 与固定规划示例

[VLM PPO 任务](models/qwen3_vl_8b_ppo.json) 使用独立 Qwen3-VL critic，actor 与 critic 都冻结视觉部分；只训练语言骨干及 critic 标量头。使用 `hardware/h200_nvl_uniform_4gpu.json` 和显式估算库可执行示例。该硬件文件是均匀域参考配置，不是新增真机测量。

固定规划示例：

```bash
CUDA_VISIBLE_DEVICES= PYTHONPATH=src \
  ../.venvs/llmservingsim/bin/python -m postsim run \
  --hardware configs/hardware/h200_nvl_uniform_3gpu.json \
  --model configs/models/qwen3_vl_ivideogpt_grpo.json \
  --cost-database profiles/estimated/cost_database.json \
  --output outputs/qwen3_vl_planning
```

策略使用 rank 0/1，iVideoGPT 使用 rank 2；两者共享硬件描述但分别记账。任务引用世界模型的 Transformer、视频 tokenizer 编/解码和动作条件结构，AR 调用 LLMServingSim 原生 Llama trace，PostSim 展开视频 codec 算子，合成 `Operation` 图复用现有 SimAI 阶段接口及 host/copy/共享资源；用户不提供整调用耗时。任务中的 `planning.world_model` 是结构描述，支持内联对象或相对任务文件的架构 JSON 引用，包含 `model_type: "ivideogpt"`、`checkpoint`、官方 `transformer_config` 和 `tokenizer_config`，以及 `action_dimensions: 4`、`parameter_dtype: "float32"`、`compute_dtype: "bfloat16"` 和 `generation: {do_sample: true, temperature: 1.0, top_k: 100}`。`prepare_task` 解析结构后，逐帧调用规则派生实际算子、KV 和视频特征存活，不提供调用耗时字段，也不要求预先构造整次后训练总图。

每轮[工作负载](workloads/qwen3_vl_ivideogpt_fixed.json)的 `planning` 按动作步骤列出：

- `sample_ids`：此步生成的动作样本，每个样本恰好出现一次。
- `world_calls`：`replica` 指世界模型副本序号，`action_sample_ids` 给出一个调用 batch，`predicted_frames` 给出每个请求的输出帧数。同一动作可重复列出，表示多个候选预测。
- `consumers`：`request_index` 选择该 batch 的输出，`sample_id`、`media_id` 指向后续步骤的视觉输入。媒体网格必须覆盖所有预测帧；模型只模拟这些固定关系，不运行数值规划。

同副本调用串行、不同副本并行；本步世界调用完成后，解码 BF16 像素回传 CPU，处理为 FP32 patches，再送入实际接收样本的策略 TP 实例。CPU 处理按一次提交加主要访存量/带宽估计。示例无真实视频文件；首步媒体作为已处理的 CPU 输入，后续媒体由世界调用产生。每步动作对应一个训练样本，所有步骤结束后统一更新并保留完整 actor 发布。

`report.json` 单列策略生成、世界预测、像素处理和世界请求/帧数。它们已包含在 `generate_total_s` 中，不再次加到整轮耗时。CPU处理按提交与主要访存量/CPU带宽估算；世界模型与视觉主要计算读取正式算子库。已有规划精度结果见[实验汇总](../../.artifacts/experiments/dac2027/accuracy/comparison.md)，不据此将其他配置自动视为已验证。世界模型完整调用测量只作独立验证，不替换其内部算子执行。

## 环境、基准与生成文件

- 后端安装位置和算子数据库位置属于运行环境，可用 `--serving-repository`、`--simai-binary`、`--cost-database` 指定；默认使用当前仓库布局。CPU 准备使用 `--verl-repository`（默认 `related_work_code/verl`），按 strategy 自动选择 `verl_probe` 或 `verl_megatron_prepare` 环境，也可用 `--verl-python` 指定。VLM 还需要 vLLM 和官方 processor 元数据，但不加载权重或启动 GPU。生成通信默认值仍由所选 LLMServingSim 仓库按硬件名称加载。
- `profiles/cost_database.json` 及关联文件保存共用的 H200 参考测量与实现标识；`profiles/hardware/` 是这些测量的能力描述，不再是正式仿真的目标机器入口。参考数据经同一估算方法迁移，不要求目标机器实测。
- `profiles/communication/` 保留测量、拟合范围与诊断证据，不参与正式参数读取。生成分类校准参数和 endpoint 维护在 LLMServingSim `hardware.yaml`，共同物理链路、训练参数和主机传输参数维护在 PostSim 硬件文件。
- CPU/VMM 事务预设和原生后端固定算法系数继续作为跨目标共用的参考模型常数。通用指使用同一规则/常数，并不声称已经验证所有目标的精度。
- 输出中的 `verl/workload.json` 保存自动取得的布局/微批，`verl/resolved_config.yaml` 保存展开后的原生配置，`verl/source.log` 用于检查 CPU 准备失败。`physical_cluster.json`、`physical_topology.txt`、`network.conf`、`models/` 是后端输入；`config.json` 保存展开后的任务与环境位置。生成侧生效参数见 `backend/network*.yml` 与 `backend/system.json`。这些均为运行产物，不作为下一次手工维护的输入。

`models/architectures/qwen3_30b_a3b_2507.json` 与 `qwen3_vl_8b.json` 保存官方 HF 结构配置，供 CPU 适配与成本采集使用。Qwen3-VL 与完整Qwen3-MoE均完成两轮原生整程机制检查；多配置真机精度对照另保存在工作区实验目录。MoE 使用训练 TP2/EP4、生成 TP2/engine-DP4/EP8，发布按不同专家布局转换；所有阶段保留实际通信和主要状态。结构来源分别为 Qwen3-30B-A3B-Instruct-2507、Qwen3-VL-8B-Instruct 的官方模型仓库。


八卡MoE示例（仅CPU仿真；跨域边权和未标定通信系数是工程示例，计算优先使用正式实测族）：

```bash
CUDA_VISIBLE_DEVICES= PYTHONPATH=src \
  ../.venvs/llmservingsim/bin/python -m postsim run \
  --hardware configs/hardware/h200_nvl_8gpu_graph_example.json \
  --model configs/models/qwen3_30b_a3b_megatron_grpo.json \
  --cost-database profiles/estimated/cost_database.json \
  --output outputs/qwen3_30b_moe
```

该图默认使用 FlowSim；若改为 ns-3，须另补交换链路对应的 ECN 阈值。FlowSim 不要求这些未使用的包级参数。

将任务换为 `models/qwen3_30b_a3b_megatron_ppo.json` 可运行相同八 rank 池上的 MoE PPO，critic 为独立 Qwen3-8B；两轮原生机制检查已通过；此拓扑的通信继续使用显式工程系数，不能视作新增真机硬件规格。

VLM 的视觉编码与 P 合置，正常 D 不重做视觉；D 本地重算时复用同一媒体描述。规划中 `generation.deployment` 只划分策略 GPU 池，`planning.world_model_ranks` 和世界模型结构保持独立。P/D 两侧均使用完整权重与各自视觉 TP 布局，不增加 E 池配置。
