# PostSim

PostSim 是面向大模型同步强化学习后训练的算子级仿真框架。给定硬件拓扑、模型结构、并行策略和样本长度，PostSim 可估算一轮 GRPO 或 PPO 的执行时间、显存峰值、KV 缓存需求及通信和搬运量。

## 工作原理

PostSim 通过 verl 在 CPU 上确定参数布局和微批划分，将训练、评分和更新展开为算子与通信任务。生成批次由 LLMServingSim 根据请求进度和 KV 可用容量动态确定。PostSim 在同一条时间线上跟踪参数、梯度、优化器状态和缓存，处理角色切换、权重发布及数据就绪依赖。

| 组件 | 功能 |
|---|---|
| 训练 | FSDP2 和 Megatron，支持数据、张量及专家并行。SimAI 执行训练图，SimCCL 和 FlowSim 模拟集合通信 |
| 生成 | LLMServingSim 和 ASTRA 模拟动态分批、KV 管理及通信，支持预填充与解码合置或分离 |
| 评分与更新 | 规则评分或独立奖励模型，PPO 另含独立 critic 的价值估计与更新 |
| 模型 | Qwen3、Llama 类稠密模型、Qwen3-MoE、Qwen3-VL，以及策略模型调用 iVideoGPT 的固定规划流程 |

## 安装与使用

在仓库根目录使用 Python 3.10 或更高版本安装命令行工具。

```bash
python -m pip install -e .
python -m postsim --help
python -m postsim run --help
```

完整仿真还需要构建[原生后端](related_work_code/README.md)，准备与训练策略匹配的 verl Python 环境，并提供[算子成本数据](profiles/README.md)。安装 Python 包不会自动完成这些步骤。

下面的示例在两张模拟的 H200 上执行三轮 Qwen3-8B GRPO。将 `SIMAI_BINARY`、`VERL_PYTHON` 和 `COST_DATABASE` 分别设为 SimAI 可执行程序、verl 解释器和成本库入口的路径。输出目录须为新目录。

```bash
python -m postsim run \
  --hardware configs/hardware/h200_nvl_nv6_2gpu.json \
  --model configs/models/qwen3_8b_grpo.json \
  --simai-binary "${SIMAI_BINARY:?}" \
  --verl-python "${VERL_PYTHON:?}" \
  --cost-database "${COST_DATABASE:?}" \
  --output outputs/qwen3_8b_grpo
```

硬件描述指定算力、容量、拓扑与主机链路。任务描述引用模型结构和本轮样本，定义训练与生成策略。仿真无需加载模型权重或启动真实训练。更多示例见[配置说明](configs/README.md)。

## PD 分离部署

不填写 `generation.deployment` 时保持原合置路径。启用 PD 时，将任务中 `generation.deployment` 的值设为以下对象（示例为八卡 MoE；稠密模型的 EP 填 1）：

```json
{
  "mode": "pd",
  "prefill": {
    "replica_groups": [[0, 1, 2, 3]],
    "tensor_parallel_size": 2,
    "expert_parallel_size": 4,
    "max_num_batched_tokens": 8192
  },
  "decode": {
    "replica_groups": [[4, 5], [6, 7]],
    "tensor_parallel_size": 2,
    "expert_parallel_size": 2,
    "max_num_batched_tokens": 1024
  }
}
```

每个 `replica_groups` 成员是一台逻辑生成引擎的物理 rank 列表，组内按 TP 连续切成调度副本，列表顺序同时定义专家归属。P/D 必须无重叠地覆盖策略 GPU 池；两侧可分别覆盖 batch、显存预算等已有运行参数，其余继承外层 `generation`。EP 取 1 或覆盖该引擎完整 TP×DP 组。KV dtype、块大小保持一致，TP 需整除 KV heads。

P 完成请求的全部 prefill 并产生首个输出 token，该 token 包含在工作负载的输出长度中；其余 token 由 D 生成。D 先准入 KV，再按源/目标 TP 的 head 分片传输完整 KV 块；收到后才能 decode，源页同时释放。不同请求的 P、传输、D 可并行，网络继续使用原生 ASTRA 解析模型。P/D 分别计费权重与 KV，训练更新后按各自布局发布同一版本，继续正常同步 GRPO/PPO。

VLM 的视觉编码与 P 合置。P 完成视觉与上下文计算后交接 KV，正常 D 只继续生成；两池仍按各自 TP 保留并发布完整模型权重。若 D 的 KV 被抢占，则在 D 本地按需上传媒体、转换并重算，其他实例继续执行。视觉权重、静态缓冲、特征缓存和工作区按实际实例计费，不要求两池 TP 或批次预算相同。

固定规划只对策略 VLM 做 PD：每步策略生成排空后调用原部署的 iVideoGPT，经像素回传与 CPU processor 接到下一步 P。世界模型不拆 P/D，不新增跨步骤缓存或跨角色流水。请求仍使用原有 `media`（网格与 token 位置）和规划描述，无需填写另一套 PD 媒体输入。

`report.json` 的关键指标增加 KV 传输字节、消息数、传输活动时间和准入等待，`pd` 部分保存两池布局、工作量及交接记录。活动时间可能重叠，不能直接相加成整程耗时。生成网络模型不模拟动态流争用。VLM 与规划策略也使用同一 PD 部署入口，神经评分保持原合置路径。

## 读取结果

仿真报告的 `key_metrics` 汇总整轮与各角色耗时、样本及 token 吞吐量、请求延迟、显存与 KV 峰值、集合通信和数据搬运量。明细按轮次和设备组织。显存峰值反映建模对象的同时占用，通信字节数表示逻辑消息量。存在重叠的执行时间不能直接相加。

如需从完整的仿真输出重新生成报告，可运行：

```bash
python -m postsim report --simulation outputs/qwen3_8b_grpo
```

## 开发与测试

- [核心实现](src/postsim/)和[测试指南](tests/README.md)
- [后端源码版本](related_work_code/VENDORED_SOURCES.md)和[接口改动](related_work_code/LOCAL_MODIFICATIONS.md)

## 开源许可证

PostSim 自有代码采用 [Apache License 2.0](LICENSE)。[第三方源码与补丁](related_work_code/VENDORED_SOURCES.md) 保留各自的许可证及版权声明。复用或分发这些组件时，请查阅相应目录中的许可条款。
