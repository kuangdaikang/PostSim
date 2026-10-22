# PostSim 基准数据库

这里只保留当前仿真和后续补测需要的数据，使用原生 JSON/CSV 格式。测试安排见[基准库补测计划](基准库补测计划.md)，成本模型见[迁移方案](../跨硬件与跨模型迁移改造方案.md)。旧版本快照、兼容链接、重复官方示例及退出正式路径的运行时表已删除。

## 当前数据库

| 目录 | 内容 | 用途与边界 |
|---|---|---|
| **compute/** | [H200 算子库](compute/h200_nvl/operators.json)，624条纯GPU记录 | 主要前后向、损失、FSDP/优化器及GPU转换，供可缩放成本接口使用 |
| **generation/** | [原生生成表](generation/h200_nvl/serving)、[35形状采样库](generation/h200_nvl/sampler.json)、[模型结构](generation/models) | 保留 CSV/meta/hardware 层级；模型结构不是测量值，训练与生成实现族分开 |
| **communication/** | [训练有效拓扑](communication/h200_nvl/nv6_dp2_effective_topology.txt)、[生成AR/AG数据](communication/h200_nvl/nv6_tp2_collectives.json) | 本机两卡校准与验证数据，不直接作为其他硬件的带宽 |
| **hardware/** | [H200 NVL](hardware/h200_nvl.json)、[A100 SXM 80GB](hardware/a100_sxm_80gb.json) | 公开规格及来源，不是实测成本，也不包含完整服务器拓扑 |

CPU/VMM 不建设专用服务库，不同准备/管理位置分别使用预设值，同一位置跨硬件、模型共用；保留原生依赖与并行。数值与近似边界见[框架设计 §6.3](../../paper/dac2027/proposal/大模型后训练仿真框架设计.md)，不作为测量数据库条目。已有诊断结论见 [validation](../validation/README.md)，原始测量仍在 `.artifacts/`。SimAI 示例直接使用[上游源码中的文件](../../related_work_code/simai/aicb/workload/aiob_inputs/Example.txt)，不在此重复复制。

## 仿真读取入口

正式同步 GRPO 使用 `role_models.kind="fsdp2"` 和必需的 `portable_costs`，不回退旧查表路径。以下路径从项目根目录书写；实际配置字段相对于配置文件目录解析：

| 字段 | 当前数据 |
|---|---|
| `role_models.cost_table` | `profiles/compute/h200_nvl/operators.json` |
| `portable_costs.serving_profile` | `profiles/generation/h200_nvl/serving/perf/H200NVL/Qwen/Qwen3-8B/bf16/tp2` |
| `portable_costs.serving_model_config` | `profiles/generation/models/Qwen/Qwen3-8B.json` |
| `portable_costs.sampler_baseline` | `profiles/generation/h200_nvl/sampler.json` |
| `portable_costs.baseline_hardware` | `profiles/hardware/h200_nvl.json` |
| `portable_costs.target_hardware` | 所需目标规格文件 |

目标模型、负载、训练/生成拓扑与传输路径另行提供；H200 基准不意味着目标沿用本机链路。完整配置与 CPU 集成入口见[迁移联合用例](../tests/test_portable_grpo.py)，它验证功能而非跨硬件精度。

## 补充数据的规则

- **算子：** `entries` 按 `kernel + dtype + shape + sequence_lengths` 区分，时间为 `duration_ns`；保留软件/硬件、实现和测量来源。估算值不写成实测行。
- **生成：** CSV 使用原表头和元数据单位；采样 JSON 的 `rows` 使用 `time_us`，保留重复样本与采样合同。不同算法分支不得混合。
- **通信：** 保留消息量、rank/路径和拟合/留出条件；训练 Gbps 与生成 GiB/s 显式换算，有效带宽与物理规格分开。
- **入库：** 原始输出先写 `.artifacts/profiles/<轮次>/` 新目录；核对计时边界、干扰和留出表现后更新当前库。当前库不维护旧版兼容副本；旧实验按其原始记录解释，不能把旧报告改称使用新表。

`profiles` 提供当前成本输入，`validation` 保留研究结论，`.artifacts` 保存原始轨迹和实验输出。历史记录中的旧路径是当时条件的描述，不承诺旧配置继续可运行。
