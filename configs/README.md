# 仿真输入

`--hardware` 指定目标硬件，`--model` 指定模型与后训练任务。任务通过相对路径引用[模型结构](models/architectures/)和[工作负载](workloads/)。运行命令及后端要求见[安装与使用](../README.md#安装与使用)。

## 示例选择

| 任务 | 主要设置 |
|---|---|
| [Qwen3-8B GRPO](models/qwen3_8b_grpo.json) | [双卡 H200](hardware/h200_nvl_nv6_2gpu.json)、FSDP2、[三轮 GSM8K 样本长度](workloads/gsm8k_qwen3_8b_3rounds.json) |
| [Qwen3-8B PPO](models/qwen3_8b_ppo.json) | [四卡 H200](hardware/h200_nvl_uniform_4gpu.json)、独立 critic、GAE、两个 TP2 生成副本 |
| [Megatron GRPO](models/qwen3_8b_megatron_grpo.json) | 稠密模型的 Megatron 训练配置 |
| Qwen3-30B-A3B [GRPO](models/qwen3_30b_a3b_megatron_grpo.json) / [PPO](models/qwen3_30b_a3b_megatron_ppo.json) | [八卡拓扑示例](hardware/h200_nvl_8gpu_graph_example.json)，训练与生成采用不同的专家布局 |
| Qwen3-VL [GRPO](models/qwen3_vl_8b_grpo.json) / [PPO](models/qwen3_vl_8b_ppo.json) | [固定媒体形状](workloads/qwen3_vl_fixed_media.json)，PPO 使用独立视觉语言 critic |
| [世界模型规划](models/qwen3_vl_ivideogpt_grpo.json) | [三卡 H200](hardware/h200_nvl_uniform_3gpu.json)，策略使用 rank 0、1，iVideoGPT 使用 rank 2 |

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

八卡示例包含两个四卡互连域。跨域链路为示例值，使用时应按目标机器修改。

## 模型与任务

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

`generation.deployment` 控制预填充和解码的设备布局。省略该字段时采用合置部署，分离部署见 [PD 配置](../README.md#pd-分离部署)。

`trainer.critic_warmup` 按原生 verl 的 global step（从 1 开始）解释；例如设为 2 时只跳过第一轮 actor 更新。必要前向、critic 更新和发布保留，预热轮发布同一 actor 版本。

## 视觉输入

VLM 工作负载增加 `media`：媒体类型、`grid_thw` 及其在 prompt 中的 `token_spans`，不输入真实像素。`processor` 可指定本地官方 tokenizer/processor 元数据目录；vLLM 在 CPU 上计算原生编码器预算，不加载模型权重。生成保持默认视觉 TP，训练冻结范围包括视觉编码器及 merger/投影；前端与融合按实际网格和局部形状展开算子，共用公共成本库，不输入整前端耗时。

推理输入在每次调用入口统一上传到路由选定的 TP ranks：FP32 pixels 与 int64 grid 搬运后转换为 BF16，保留至本次调用完成。搬运使用硬件共享链路，转换读取公共算子库。这一近似省去了逐调度批的上传回调，但会提前占用输入显存，并忽略上传与本次推理计算的重叠。同一次调用内各副本共用入口准备屏障；上传和转换本身只占实际接收 ranks 的资源。

## 神经奖励模型

[文本 GRPO](models/qwen3_8b_grpo_reward.json) 和 [VLM PPO](models/qwen3_vl_8b_ppo_reward.json) 示例使用独立冻结的 Qwen3-8B/Qwen3-VL-8B 骨干及标量奖励头；这是性能结构描述，不表示已有训练好的 reward checkpoint。通过 `reward.reward_model.enable` 及原生 `reward.reward_model.rollout` 指定 vLLM、TP/DP 和显存预算，评分与策略共用 GPU 池，按正常 verl sync 顺序执行。

评分读取 prompt＋response 的总长度，原生分块 prefill 后只对最后一个 token 池化、转换并执行 FP32 标量头，不产生 decode、词表头或采样。保留独立 KV 池和一级休眠：每次评分前从 CPU 恢复权重及 KV，结束后备份权重回 CPU 并释放 KV。奖励模型不训练、不参与 actor 发布；评分请求和搬运在报告单列。输入不需要奖励数值，也不模拟文本内容引起的重分词差异。


VLM 奖励模型沿用 actor 的 processor 元数据。离线使用时，可将 `processor` 设为相对于任务描述的元数据目录。

## 世界模型规划

`planning.world_model` 支持内嵌结构，也可引用 [iVideoGPT 结构](models/architectures/ivideogpt_bair_64_act_cond.json)。PostSim 根据动作条件、视频编解码和自回归步骤展开计算与缓存需求。

每轮[工作负载](workloads/qwen3_vl_ivideogpt_fixed.json)的 `planning` 按动作步骤列出：

- `sample_ids`：此步生成的动作样本，每个样本恰好出现一次。
- `world_calls`：`replica` 指世界模型副本序号，`action_sample_ids` 给出一个调用 batch，`predicted_frames` 给出每个请求的输出帧数。同一动作可重复列出，表示多个候选预测。
- `consumers`：`request_index` 选择该 batch 的输出，`sample_id`、`media_id` 指向后续步骤的视觉输入。媒体网格必须覆盖所有预测帧；模型只模拟这些固定关系，不运行数值规划。

同副本调用串行、不同副本并行；本步世界调用完成后，解码 BF16 像素回传 CPU，处理为 FP32 patches，再送入实际接收样本的策略 TP 实例。CPU 处理按一次提交加主要访存量/带宽估计。示例无真实视频文件；首步媒体作为已处理的 CPU 输入，后续媒体由世界调用产生。每步动作对应一个训练样本，所有步骤结束后统一更新并保留完整 actor 发布。

报告中的 `generate_total_s` 已包含策略生成、世界模型预测和像素处理时间。分析整轮耗时时无需重复相加。
