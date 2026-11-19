# PostSim 后端与对照源码

运行时后端及已初始化依赖按普通源码快照管理，保留上游许可证，不使用 gitlink。独立 baseline 保留自己的 Git checkout，由 PostSim 的 `.gitignore` 排除。完整来源和 commit 见 [VENDORED_SOURCES.md](VENDORED_SOURCES.md)，接口、正确性修复及执行优化见 [LOCAL_MODIFICATIONS.md](LOCAL_MODIFICATIONS.md)。

| 目录 | 当前用途 | 管理方式 |
|---|---|---|
| `simai/` | 训练、必要前向及转换的原生 DAG 执行；SimCCL＋FlowSim 通信 | 提交源码及已初始化依赖 |
| `llmservingsim/` | 生成调度、KV及推理图展开；配套 ASTRA/Chakra | 提交源码及已初始化依赖 |
| `verl/` | CPU 分批、meta 布局和真实后训练运行时契约 | 提交固定 commit 及本地适配，不以包内版本字符串代替来源记录 |
| `megatron_bridge/` | verl Megatron 配置转换和参数映射；CPU配置入口与执行依赖分离 | 提交官方0.5.2源码及本地修改 |
| `ivideogpt/` | 动作条件Transformer、视频tokenizer和官方执行的结构依据；PostSim按算子展开规划路径 | 提交未修改的固定源码，权重另存 |
| `realhf/` | ReaL层级/RPC估计器baseline，保留同步、容量、带宽与参数族修复 | 本地保留，Git忽略 |
| `simai_baseline/`、`llmservingsim_baseline/` | 独立阶段组合baseline；仅保留既有功能修复与必要输入接口适配 | 本地保留，Git忽略 |
| `rlinf/` | 历史自动放置估计器参考，已退出baseline | 本地保留，Git忽略 |
| `astra_sim/`、`frontier/`、`vidur/`、`proteus/` | 未接入当前执行路径的参考实现 | 本地保留，Git忽略 |
| `vllm/`、`flash-attention/` | 查阅/编译来源；运行环境使用已安装的软件包 | 本地保留，Git忽略 |

SimAI快照包含SimCCL、配套网络及AICB；FlowSim直接编译来源表指定分支的核心，并接入原生事件时钟。LLMServingSim快照包含配套ASTRA、Chakra、分析网络/内存后端及必要辅助库。未初始化的可选依赖、编译输出、缓存、安装包、日志和权重不提交。

生成侧部分上游性能数据用于后端回归，随源码保留；它们不是PostSim正式H200算子库的替代。正式计算成本与来源见 [profiles](../profiles/README.md)。iVideoGPT和视觉前端均按算子建模，不读取整模型调用耗时。

## Baseline与实验入口

两条baseline为ReaL和纯SimAI＋LLMServingSim，按 [BASELINE_PROTOCOL.md](BASELINE_PROTOCOL.md) 执行。可使用公共算子库合成原生性能输入，并做配置适配及正确性修复；不移植PostSim的DAG、状态时间线或工具原本缺失的后训练阶段。

- ReaL：调用原生层/RPC公式、重排planner和C++调度器，适配目标有效层耗时、分片容量及参数族布局。
- 阶段组合：独立SimAI Analytical＋LLMServingSim scheduler/ASTRA，只统计各自原生覆盖的计算与通信。两套baseline源码不包含PostSim运行后端的扩展执行机制。

当前驱动、输入合成及复现说明在 [DAC2027 baseline驱动](../../.artifacts/paper_experiments/baselines/README.md)，固定结果见 [正式对照](../../.artifacts/experiments/dac2027/baselines/comparison.md)。ReaL和阶段组合使用各自明确的成本口径及硬件参数，后续实验沿用同一规范；RLinf、Frontier、Charon及无源码的RLSim不参与当前对照。

## 构建与版本记录

从PostSim根目录构建原生SimAI，输出目录必须不存在：

```bash
python tools/build_simai_ns3.py --repository related_work_code/simai \
  --output ../.artifacts/builds/simai_ns3_new
```

该构建包含默认FlowSim执行路径。LLMServingSim配套ASTRA构建入口为其 `scripts/compile.sh` 与 `astra-sim/build/astra_analytical/build.sh`；共享服务器上按需要限制构建并行度。原生二进制不随Git分发。

原运行时快照的嵌套Git元数据已移至研究工作区 `.artifacts/source_git_metadata/`，仅供恢复上游历史，不是运行依赖。版本、许可证和保留改造统一在本目录上述两份记录中维护。
