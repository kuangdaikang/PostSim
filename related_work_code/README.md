# PostSim 调用的第三方源码

本目录已纳入 PostSim 仓库。以下源码及本地适配按普通文件快照提交，必要依赖已随源码展开，不使用嵌套 Git 仓库或 gitlink。

| 目录 | 实际用途 | 管理方式 |
|---|---|---|
| `simai/` | 原生训练/DAG 执行、SimCCL/ns-3 通信；AICB 原生训练参照 | 提交源码及已初始化依赖 |
| `llmservingsim/` | 生成调度、KV 与计算图；配套 ASTRA-sim 和 Chakra | 提交源码及已初始化依赖 |
| `verl/` | 实际 CPU 分批、模型 meta 布局与真实实验运行时契约 | 提交 v0.9.1 源码及本地适配 |
| `astra_sim/`、`frontier/`、`vidur/`、`realhf/`、`proteus/` | 未接入当前执行路径的独立参考实现 | 本地保留，Git 忽略 |
| `vllm/`、`flash-attention/` | 本地查阅/编译来源；当前环境使用已安装的软件包 | 本地保留，Git 忽略 |

SimAI 包含 SimCCL、ns-3-alibabacloud、AICB；LLMServingSim 包含其配套 ASTRA-sim，以及已初始化的 Chakra、分析网络/内存后端、fmt、spdlog、yaml-cpp。保留上游许可证。基线版本见 [VENDORED_SOURCES.md](VENDORED_SOURCES.md)，本地算法与接口修改见 [LOCAL_MODIFICATIONS.md](LOCAL_MODIFICATIONS.md)。

未使用且未初始化的可选依赖不纳入；原生编译输出、缓存、安装包和运行日志不提交。生成侧部分上游性能数据被现有回归测试使用，随对应源码保留，不能把它们当作 Qwen3/H200 的测量结果。

原嵌套 `.git` 与 `.gitmodules` 已备份到研究工作区 `.artifacts/source_git_metadata/20261022_postsim_vendor/`。此备份仅供恢复原 Git 历史，不是运行依赖；以后修改这三套源码直接由 PostSim 仓库记录。旧源码调研说明移至本地 `validation/相关工作源码调研.md`，不提交。

从 PostSim 根目录构建原生 SimAI（输出目录必须未存在）：

```bash
python tools/build_simai_ns3.py --repository related_work_code/simai \
  --output ../.artifacts/builds/simai_ns3_new
```

LLMServingSim 的配套 ASTRA 构建说明见其 `scripts/compile.sh` 与 `astra-sim/build/astra_analytical/build.sh`；后者默认并行度较高，共享服务器应限制构建并行度。源码移动后当前本地构建缓存与软链接已修正，既有二进制保留在本地，不随 Git 分发。
