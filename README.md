# PostSim

PostSim（Post-Training Simulator）模拟大模型后训练的工作流、主要计算与通信、状态驻留和容量约束。框架与具体仿真后端分离，当前同步执行骨架包含 GRPO 和 PPO：生成、休眠、评分、必要前向、优势处理、更新与权重发布；PPO 另含独立 critic 的 value 前向与更新。

当前版本为 0.3.0。已接通 Qwen3/Llama 类稠密模型的 FSDP2 和 verl Megatron 路径、Qwen3-MoE 的 DP/TP/EP，以及 Qwen3-VL 冻结视觉的同步 GRPO/PPO。评分可用规则事务或独立冻结的文本/VLM 标量奖励模型。固定 iVideoGPT 规划已接通：任务提供世界模型 Transformer 与视频编解码结构，AR 复用 LLMServingSim 原生 Llama trace，PostSim 展开视频 codec 算子，共同交现有 SimAI 阶段图接口执行；每步动作一个样本，独立世界模型设备执行预测，解码像素经 CPU processor 送入后续策略动作。新增能力使用显式工程估算成本，功能检查不代表精度验证；不支持任意模型、异步执行或跨角色流水。

## 仓库内容与提交范围

| 路径 | 内容 | Git 管理 |
|---|---|---|
| `src/postsim/` | 核心、后端适配器、工作展开与报告 | 提交 |
| `tests/` | 按机制保留的必要回归 | 提交 |
| `configs/` | 正式仿真的硬件配置与模型/任务描述 | 提交 |
| `profiles/` | 当前算子、生成、通信基准及硬件描述，JSON/CSV 原生格式 | 提交，补测后持续更新 |
| `tools/` | 原生后端构建脚本 | 提交 |
| `related_work_code/` | SimAI、LLMServingSim、verl 及必要依赖与本地改动 | 仅提交实际调用的源码快照，其他参考实现忽略 |
| `pyproject.toml`、`README.md`、`.gitignore` | 包配置和仓库入口 | 提交 |
| `validation/` | 仍支撑研究结论的先导、校准与留出证据 | 本地保留，忽略 |
| 缓存、虚拟环境、构建及运行输出 | 可重建产物或大规模原始数据 | 忽略 |

`.gitignore` 不排除基准库中的 JSON、CSV 或通信拓扑。历史证据与研究文档不参与正式成本读取；废弃开发记录和可再生的旧仿真展开产物不长期保留。

## 执行结构

- `workflow.py`、`workload.py`：本次运行的样本长度、组和 epoch/minibatch 顺序，以及同步阶段规则。
- `training.py`、`policy.py`、`publication.py` 与 `megatron*.py`：分别展开 FSDP2、Megatron 主要算子、通信、存储和原生权重发布；按角色生成执行 DAG。
- `vision.py`、`frozen_components.py`、`serving_vision.py`：视觉算子展开、训练特征生命周期及生成视觉 TP/媒体缓存。
- `reward.py`：独立冻结奖励模型的权重唤醒、完整序列分类及一级休眠；复用同一推理适配器与存储账本，不计入策略生成吞吐。
- `planning_input.py`、`planning.py`：固定动作步骤、世界模型结构驱动的算子执行/消费者、独立资源池、像素准备与传输；生成器内部保留原生调度。
- `preparation.py`：在具体事务处插入预设 host 服务，区分 CPU 提交与 GPU 完成，保留已提交工作的重叠。
- `state.py`、`training_state.py`、`execution.py`：主要存储、容量准入、读写就绪及释放；由原生节点回调推进。
- `backends/simai_dag.py`：原生 SimAI＋SimCCL 执行训练、必要前向和发布，网络可选 ns-3 包级或 FlowSim 流级；`backends/llmservingsim.py` 使用 LLMServingSim＋ASTRA 执行生成或标量分类。
- `backends/synchronous.py`、`runner.py`：同步阶段时间与状态协调，不另建 Python 事件内核。

计算成本依据基准工作量和目标硬件能力缩放；搬运按数据量、路径与共享带宽估算；集合通信使用原生后端，通过有效带宽和已有 endpoint 参数校准，设置见 [profiles](profiles/README.md)。CPU/VMM 仅按事务预设成本，不要求目标硬件实测，也不展开 allocator 内部。

训练通信默认使用 `simai.network_backend: "flowsim"`；日常仿真与整程精度对照优先用 FlowSim，仅通信精度专项验证时切换 `"ns3"` 包级传输。当前直接编译上游 FlowSim 的 `Topology/Chunk/Device` 核心，保留其带宽分配方法；适配 `EventQueue` 和 SimCCL 回调，实际推进流进度与完成事件。两者共用当前 SimCCL、拓扑、启动延迟和事件时钟；生成通信仍由 LLMServingSim 执行。流级路径尚未校验与真机的通信精度，支持边界和分支适配见[本地修改记录](related_work_code/LOCAL_MODIFICATIONS.md)。

训练和生成通过 [profiles/cost_database.json](profiles/cost_database.json) 读取同一个逻辑算子库，共用成本实例。正式库现有351088个运行时键，参考标签统一H200 NVL；新增PPO/MoE、视觉和视频算子已并入，19791个dev与40763个holdout点独立保存、不参与拟合。测量按实际实现、dtype与局部形状选取；FA2/FA3、融合/未融合等实现分别保留，底层采集文件无需合并成一个大文件。

## 环境与后端源码

以下命令均从本仓库根目录执行。核心包要求 Python 3.10+：

```bash
python -m pip install -e .
python -m postsim --help
```

原生集成还需要对应后端构建产物及其 Python 依赖；仅安装核心包不会安装 SimAI、LLMServingSim、Chakra 或 verl。当前本地开发布局为：

```text
llm_post_train_sim/
├── postsim/                 # 本仓库，包含 profiles/tools/validation
│   └── related_work_code/   # SimAI、LLMServingSim、verl 源码快照
├── .artifacts/              # 构建、模型、数据集及原始实验输出
│   ├── cost_collection/     # 独立成本采集、入库准备及其检查
│   └── validation_tools/    # 真机观测、精度比较及 baseline 驱动
├── .venvs/                  # 现有 llmservingsim、verl_probe 环境
└── paper/
    ├── related_work/        # 论文 PDF
    └── dac2027/
        ├── background/
        ├── proposal/
        └── template/
```

后端位置默认按上述布局定位，也可用 CLI 的环境路径选项指定；硬件与任务仍为两个用户入口，生成通信由所选 LLMServingSim 的公共 `hardware.yaml` 按硬件名称加载。**后端包含项目所需的本地扩展，上游原版不能直接替代。** 这些改动随本仓库管理，见[提交范围与依赖说明](related_work_code/README.md)、[基线版本](related_work_code/VENDORED_SOURCES.md)及[本地修改记录](related_work_code/LOCAL_MODIFICATIONS.md)。

## 运行与检查

按修改范围选择必要的 CPU 测试，不占用 GPU。修改配置入口或完整流程时运行：

```bash
CUDA_VISIBLE_DEVICES= PYTHONPATH=src:tests \
  ../.venvs/llmservingsim/bin/python -m unittest test_configuration test_portable_grpo -v
```

其他修改按 [测试说明](tests/README.md) 选择对应模块；文档和普通记录整理无需运行仿真。仅跨核心模块的改动才运行精简后的整套检查，不再把所有测试作为每次修改的固定步骤。需要 verl 的 CPU/meta 检查另用 `POSTSIM_VERL_PYTHON` 指定其解释器；缺少后端的跳过项不算已验证。

正式同步 GRPO 只需硬件配置和模型/任务描述两个参数入口：

```bash
CUDA_VISIBLE_DEVICES= PYTHONPATH=src \
  ../.venvs/llmservingsim/bin/python -m postsim run \
  --hardware configs/hardware/h200_nvl_nv6_2gpu.json \
  --model configs/models/qwen3_8b_grpo.json --output outputs/qwen3_8b_grpo
```

硬件文件管理算力、容量、主机路径和训练通信；短任务文件引用标准 HF 结构和本次负载，保留必要的 verl、生成与采样选项。运行时自动用 verl/Transformers 的 CPU/meta 路径取得参数布局和实际微批，结果保存在输出的 `verl/` 下；无需加载权重、启动 Ray/vLLM 引擎或占用 GPU。生成公共链路、分类通信和 endpoint 统一保存在 [LLMServingSim 的 H200 hardware.yaml](<related_work_code/llmservingsim/profiler/perf/NVIDIA H200 NVL/hardware.yaml>)，所有模型共用；换硬件需提供相应 YAML，不能自动沿用 H200 曲线。后端输入自动生成，不再读取历史通信记录或旧 cluster 作为正式输入。参数归属、单位与边界见 [配置说明](configs/README.md)。示例使用既有三轮 GSM8K 输入，属于诊断，非新精度验证。

CPU 准备使用仓库内固定 verl v0.9.1；按任务 strategy 自动选择 `../.venvs/verl_probe/bin/python` 或 `../.venvs/verl_megatron_prepare/bin/python`。其他安装布局可指定 `--verl-repository`、`--verl-python`。这些是运行环境路径，硬件和任务仍是两个仿真参数入口。`fsdp2-source` 保留为独立检查入口。

VLM PPO、神经奖励模型和固定规划的任务与运行示例见[配置说明](configs/README.md)。视觉前端及世界模型视频编码、动作投影、Transformer 生成和解码共用算子库，不查询整前端、整调用或整阶段成本；结果先经 CPU processor，所有动作生成完成后统一更新；视觉参数保持原生全量发布，世界模型参数持续驻留。VLM 推理在每次调用入口统一上传输入到实际接收样本的 TP ranks，调用结束释放；不模拟上传与该次推理内部计算的交错。这一近似适用于策略和视觉奖励模型，不要求每种模型/硬件重新设置延迟。

每次运行自动生成 **`report.json`**。开头的 **`key_metrics`** 逐行列出整轮/阶段秒数、吞吐、请求 latency/TTFT/TPOT 均值和 P95、最大单设备存储池峰值（GiB）、KV 使用与容量判定；其后保留紧凑的逐轮、分 rank 工作量和指标口径。逐请求记录、阶段内事件只在原始 `summary.json` / `events.jsonl` 中保存，报告不再重复。

报告引用同目录 `config.json`。存储账本不等于 allocator reserved 或设备总显存；通信工作量统计 collective 逻辑消息和显式搬运字节。带宽作为硬件输入参与通信与搬运耗时计算，不列入输出指标。尚未输出的设备资源利用率标为 `not_available`，不能把缺失项当作零或把服务耗时之和当作利用率。

保留 `summary.json`、`config.json`、`events.jsonl` 和执行图的完整仿真目录可直接整理成同一报告，无需重跑后端：

```bash
CUDA_VISIBLE_DEVICES= PYTHONPATH=src \
  ../.venvs/llmservingsim/bin/python -m postsim report \
  --simulation outputs/qwen3_8b_grpo
```

该命令读取输出目录中的 `summary.json`、`config.json`、`events.jsonl` 和执行图，并更新 `report.json`；原始仿真结果保持不变。报告中的指标是否准确，需要另与真机数据核对。

历史目录已保留核心报告并清理可再生图和事件，直接读取其中已有 `report.json`；重新展开仿真时再生成完整输出。成本采集及其测试独立维护在 [cost_collection](../.artifacts/cost_collection/README.md)，不包含在 PostSim 安装包或日常回归中；原生观测与 baseline 入口见 [validation_tools](../.artifacts/validation_tools/README.md)。

[迁移联合用例](tests/test_portable_grpo.py)检查合成单层 Llama/A100 的完整八阶段、状态和版本。新增 Megatron 稠密 GRPO、MoE GRPO、PPO 已通过真实 verl CPU 配置和两轮原生执行检查；新增算子成本已并入正式库，默认使用 `profiles/cost_database.json`；只有明确需要未测实现或工程通信系数时才显式选择 `profiles/estimated/cost_database.json`，不会隐藏回退。

两后端共用硬件节点/边拓扑，跨域带宽和延迟逐边提供，PostSim 不新增物理网络维度解析。完整 Qwen3-30B-A3B 已通过八 rank、两轮同步 GRPO 检查：训练 TP2/EP4 → 生成 TP2/engine-DP4/EP8，覆盖跨域通信、小标量屏障、发布和容量。见[八卡示例](configs/models/qwen3_30b_a3b_megatron_grpo.json)及[配置说明](configs/README.md)。新增组件计算使用统一正式算子库，未标定通信组仍为显式工程近似；完整新场景和跨域精度待验证，旧正式 `--config` 入口已移除。

## 基准与研究资料

算子成本库建设已完成，当前数据、统一缩放及计费边界见 [profiles/README.md](profiles/README.md)。正式库直接参与仿真，原始日志和trace保留在工作区 `.artifacts/`；完整后训练精度仍须与独立真机数据核对。

工作区中的 `validation/` 及 `../paper/dac2027/` 是本地研究资料，不随本仓库提交。保留证据见 [validation/README.md](validation/README.md)，工作区产物分类见 [../.artifacts/README.md](../.artifacts/README.md)。旧开发流水账和早期接入测试已清理；当前运行入口以上述命令为准。
