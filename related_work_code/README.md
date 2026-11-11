# PostSim 后端与对照源码

运行时后端及其本地适配按普通文件快照提交，必要依赖已随源码展开，不使用嵌套 Git 仓库或 gitlink。独立 baseline 则保留本地 Git checkout，由 PostSim 的 `.gitignore` 排除。

| 目录 | 实际用途 | 管理方式 |
|---|---|---|
| `simai/` | 原生训练/DAG 执行、SimCCL/FlowSim 通信，ns-3 对照；AICB 原生训练参照 | 提交源码及已初始化依赖 |
| `llmservingsim/` | 生成调度、KV 与计算图；配套 ASTRA-sim 和 Chakra | 提交源码及已初始化依赖 |
| `verl/` | 实际 CPU 分批、模型 meta 布局与真实实验运行时契约 | 提交 v0.9.1 源码及本地适配 |
| `ivideogpt/` | 冻结世界模型的官方调用与成本采集；尚未完成整程接入 | 提交固定源码，权重另存 |
| `megatron_bridge/` | verl 默认 Megatron 模型配置转换；分离 CPU 配置与可选执行依赖 | 提交 0.5.2 源码及本地修改 |
| `realhf/` | ReaL 调用级估计器 baseline | 本地保留，Git 忽略 |
| `rlinf/` | 自动放置估计器历史参考，已退出 baseline | 本地保留，Git 忽略 |
| `simai_baseline/`、`llmservingsim_baseline/` | 独立阶段组合 baseline 的未修改上游源码 | 本地保留，Git 忽略 |
| `astra_sim/`、`frontier/`、`vidur/`、`proteus/` | 未接入当前执行路径的独立参考实现 | 本地保留，Git 忽略 |
| `vllm/`、`flash-attention/` | 本地查阅/编译来源；当前环境使用已安装的软件包 | 本地保留，Git 忽略 |

SimAI 包含 SimCCL、ns-3-alibabacloud、AICB；LLMServingSim 包含其配套 ASTRA-sim，以及已初始化的 Chakra、分析网络/内存后端、fmt、spdlog、yaml-cpp。保留上游许可证。基线版本见 [VENDORED_SOURCES.md](VENDORED_SOURCES.md)，本地算法与接口修改见 [LOCAL_MODIFICATIONS.md](LOCAL_MODIFICATIONS.md)。

未使用且未初始化的可选依赖不纳入；原生编译输出、缓存、安装包和运行日志不提交。生成侧部分上游性能数据被现有回归测试使用，随对应源码保留，不能把它们当作 Qwen3/H200 的测量结果。

原嵌套 `.git` 与 `.gitmodules` 已备份到研究工作区 `.artifacts/source_git_metadata/20261022_postsim_vendor/`。此备份仅供恢复原 Git 历史，不是运行依赖；以后修改这些源码直接由 PostSim 仓库记录。旧源码调研流水账已清理，基线与本地改动以本目录记录为准。

## 精度对照入口

后续精度实验沿用[Baseline仿真与对比约定](BASELINE_PROTOCOL.md)，其中记录输入合成、原生执行方式、适配边界和复现命令；新配置更新输入，不随意更换建模方式。

| Baseline | 已核对的源码入口 | 当前对照方式 |
|---|---|---|
| ReaL 估计器 | `realhf/realhf/search_engine/estimate.py`、`realhf/csrc/search/simulate.cpp` | 目标FSDP2有效层输入与静态容量；同步/计数/共享及带宽修正已[记录](LOCAL_MODIFICATIONS.md#baseline同步执行与输入核查)，原调用级公式不变；[驱动](../../.artifacts/validation_tools/baseline_real.py) |
| SimAI＋LLMServingSim | `simai_baseline/docs/Tutorial.md`、`llmservingsim_baseline/serving/__main__.py` | 正式对照运行原生SimAI Analytical及生成scheduler/ASTRA，未移植PostSim执行机制；[驱动](../../.artifacts/validation_tools/compare_stage_combination.py) |

独立 SimAI/LLMServingSim 快照固定在现有运行时后端的上游基线提交，不包含 PostSim 本地适配。版本与官方地址见 [VENDORED_SOURCES.md](VENDORED_SOURCES.md)。标准为**适配输入，不扩充建模能力**：现有算子库、合成profile及配置/接口适配均可使用，现有功能的实现缺陷可修复并留补丁。ReaL获确认将目标FSDP2计算、串行通信和reference搬运合成有效层输入，并适配静态分片容量；原调用级公式、调度与临时内存启发式保留，不接入PostSim事件/状态模型。[报告](../../.artifacts/experiments/baselines/comparison.md)说明结果与边界。RLinf已退出baseline；错误适配结果、废弃驱动和撤回实验已清理，不混入当前统计。RLSim、Frontier与Charon不列为当前执行baseline。

各驱动完成后，用 `python ../.artifacts/validation_tools/summarize_baselines.py` 生成简明对比、54轮明细和JSON汇总；各方法的依赖、运行命令与输入范围见报告中的方法说明。本次没有GPU补测或修改PostSim正式成本库。

从 PostSim 根目录构建原生 SimAI（输出目录必须未存在）：

```bash
python tools/build_simai_ns3.py --repository related_work_code/simai \
  --output ../.artifacts/builds/simai_ns3_new
```

LLMServingSim 的配套 ASTRA 构建说明见其 `scripts/compile.sh` 与 `astra-sim/build/astra_analytical/build.sh`；后者默认并行度较高，共享服务器应限制构建并行度。源码移动后当前本地构建缓存与软链接已修正，既有二进制保留在本地，不随 Git 分发。
