# PostSim

PostSim（Post-Training Simulator）是面向大模型后训练的算子级仿真框架，建模完整流程的执行时间、主要显存占用、KV容量及通信和搬运工作量。当前版本为 **0.3.0**，采用verl同步GRPO/PPO流程：生成、休眠、评分、必要前向、优势处理、更新和权重发布；PPO包含独立critic的value前向与更新。

## 当前实现

| 部分 | 实现 |
|---|---|
| 模型 | Qwen3/Llama类稠密结构、Qwen3-MoE、Qwen3-VL，以及策略模型调用iVideoGPT的固定规划流程 |
| 训练 | FSDP2与verl Megatron；DP/TP/EP及其必需的内部切分规则，按实际算子和通信依赖展开 |
| 生成与评分 | LLMServingSim原生调度、动态batch/KV、DP/TP与MoE EP；稠密/MoE/VLM及规划策略支持合置或PD分离；规则评分或独立文本/VLM标量奖励模型 |
| 视觉与规划 | 视觉编码、merger、DeepStack及视频编解码均展开到算子；世界模型自回归由LLMServingSim展开，完整世界模型算子图交SimAI执行 |
| 跨阶段状态 | 参数、梯度、优化器、主要激活与KV的存活、准入、释放，以及训练—生成布局转换和发布 |

工作负载提供样本长度、组、训练顺序及媒体形状；固定规划另给动作步骤、世界模型调用数和依赖，不需要输入奖励或动作的具体数值。角色按正常verl sync顺序执行，角色内部保留计算与通信重叠。模型结构与执行规则需有相应适配；当前不提供异步角色流水、actor/优化器卸载或任意架构的自动适配。

已完成的时间、资源、局部缩放和效率对照见工作区[实验结果](../.artifacts/experiments/dac2027/README.md)，功能支持与已验证配置分开记录，不以一次机制检查代替新配置的精度验证。

## 执行与成本

负载构建器根据真实verl的CPU/meta准备结果展开局部DAG；同步工作流连接角色依赖，状态账本随原生执行事件更新完整时间线。生成批次由后端运行时调度形成，不要求用户手写全局执行图。

- **训练、必要前向、发布与世界模型算子图：** 适配后的SimAI＋SimCCL；网络默认使用FlowSim流级执行。
- **策略生成与神经评分：** 适配后的LLMServingSim＋ASTRA；与训练侧共用硬件的物理节点和链路图。
- **计算：** 训练、生成、视觉和世界模型共同读取[成本库](profiles/README.md)，按实现、精度、形状、计算/访存量和目标硬件能力缩放；sampler保持约定的聚合算子边界。
- **通信与搬运：** 集合通信由后端求解；CPU↔GPU搬运按字节、路径和共享传输资源计算。通信和拷贝测量只用于核对参数，不直接作为逐消息耗时表。
- **控制事务：** 按实际事务位置与依赖插入跨模型/硬件共用的预设服务，不展开allocator内部。

默认正式库为`profiles/cost_database.json`，当前包含351088个运行时成本键，参考标签为H200 NVL；dev/holdout独立保留。目标GPU的算力、HBM带宽、容量与统一`execution_efficiency`来自硬件输入，H200效率归一化为1。缺测实现只能显式选择`profiles/estimated/cost_database.json`，不会隐藏回退。

FlowSim直接编译上游核心源码并适配SimCCL与原生时钟；大规模执行的完成图回收、事件索引和图文件流式写出不改变仿真事件。包级路径保留用于专项核对。生成通信仍使用LLMServingSim的通信模型，不与训练侧混用执行器。源码版本与修改范围见[版本记录](related_work_code/VENDORED_SOURCES.md)和[本地修改](related_work_code/LOCAL_MODIFICATIONS.md)。

## 安装与运行

核心包要求Python 3.10+，以下命令从本仓库根目录执行：

```bash
python -m pip install -e .
python -m postsim --help
```

原生仿真还需已构建的SimAI、ASTRA、Chakra及生成适配依赖；verl CPU准备另需对应的FSDP2或Megatron环境。核心包安装不会代为安装这些依赖。工作区默认使用`../.venvs/llmservingsim`、`../.venvs/verl_probe`和`../.venvs/verl_megatron_prepare`，源码位于`related_work_code/`。**必须使用包含本地扩展的源码与构建产物，不能直接换成上游原版。** SimAI构建入口见[构建脚本](tools/build_simai_ns3.py)。

正式仿真有两个参数入口：**硬件描述**和**模型/后训练任务描述**：

```bash
CUDA_VISIBLE_DEVICES= PYTHONPATH=src \
  ../.venvs/llmservingsim/bin/python -m postsim run \
  --hardware configs/hardware/h200_nvl_nv6_2gpu.json \
  --model configs/models/qwen3_8b_grpo.json \
  --output outputs/qwen3_8b_grpo
```

`--output`必须是新目录。该示例使用已有三轮GSM8K长度输入；仿真不加载模型权重，不启动Ray/vLLM真实引擎，也不占用GPU。启动时由固定的vendored verl v0.9.1生成参数布局、实际微批和resolved配置，保存到输出的`verl/`。Megatron路径会自动选择相应CPU准备环境。

硬件文件提供设备、容量、拓扑、主机传输路径及训练通信设置；任务文件引用标准HF结构、本次负载和verl覆盖项。生成侧endpoint及适用的分类通信参数由LLMServingSim目标设备的`hardware.yaml`加载。后端安装路径与成本库路径属于运行环境，可用`--serving-repository`、`--simai-binary`、`--verl-repository`、`--verl-python`、`--cost-database`指定。字段和PPO/MoE/VLM/规划示例见[配置说明](configs/README.md)。

## PD 分离部署

不填写 `generation.deployment` 时保持原合置路径。启用 PD 时，在任务的 `generation` 中增加以下描述（示例为八卡 MoE；稠密模型的 EP 填 1）：

```json
"deployment": {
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

`report.json` 的关键指标增加 KV 传输字节、消息数、传输活动时间和准入等待，`pd` 部分保存两池布局、工作量及交接记录。活动时间可能重叠，不能直接相加成整程耗时。当前已通过 CPU 原生后端机制及两轮流程检查；PD 真机精度验证另行安排，动态流争用仍不在生成网络模型内。VLM 与规划策略也使用同一 PD 部署入口，神经评分保持原合置路径。

## 输出与检查

每次运行生成`report.json`，开头`key_metrics`汇总核心指标，后续按轮次、阶段和rank保留紧凑明细：

- 整轮/阶段耗时、样本与token吞吐，以及生成请求的latency、TTFT和TPOT统计。
- 主要对象显存峰值、容量准入、KV池容量/使用峰值及抢占/重算。
- 每rank计算与主机服务量、collective逻辑消息字节和显式搬运字节；生成通信另有后端活动时间。
- 配置启用时的神经评分、视觉输入和固定规划工作量。

显存是主要对象账本，不等同于allocator reserved或NVML进程总显存；collective逻辑payload不等同于物理线上流量。服务耗时可能重叠，不能累加成设备利用率。带宽是硬件输入，不作为输出指标；当前设备资源利用率标为`not_available`。

保留`summary.json`、`config.json`、`events.jsonl`及必要工作量记录的完整输出可以重新生成报告，无需重跑后端：

```bash
CUDA_VISIBLE_DEVICES= PYTHONPATH=src \
  ../.venvs/llmservingsim/bin/python -m postsim report \
  --simulation outputs/qwen3_8b_grpo
```

历史归档若已删除可再生事件/图文件，直接使用已有`report.json`。不要为更新文档或读取结果重新运行固定实验。

测试按改动选择[必要用例](tests/README.md)；文档和记录整理不运行仿真，普通修改不默认运行全套。真实verl CPU/meta检查与成本采集检查分别维护，不以缺依赖的跳过项作为通过。

## 目录与数据

| 路径 | 用途 |
|---|---|
| `src/postsim/`、`tests/` | 仿真实现与必要机制回归 |
| `configs/`、`tools/` | 用户输入示例与后端构建工具 |
| `related_work_code/` | 实际调用的源码快照、本地改动与独立baseline规范 |
| `profiles/` | 正式成本库、参考硬件和参数核对数据；当前按`.gitignore`作为本地数据维护 |
| `validation/` | 保留的先导与校准证据，不参与正式成本读取 |
| `../.artifacts/` | 成本采集、真机数据、实验工具、构建和结果；不纳入安装包 |
| `../paper/dac2027/` | 论文、研究背景与proposal |

源码提交范围以[`.gitignore`](.gitignore)为准。成本采集工具见[采集说明](../.artifacts/cost_collection/README.md)，真机观测与baseline工具见[验证工具](../.artifacts/validation_tools/README.md)；数据分类与保留原则见[工作区产物说明](../.artifacts/README.md)。
