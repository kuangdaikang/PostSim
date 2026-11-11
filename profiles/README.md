# PostSim 成本数据库

[cost_database.json](cost_database.json) 是训练、生成、视觉和世界模型共用的成本入口。参考硬件统一标为 **NVIDIA H200 NVL**；目标模型和硬件通过实际算子形状、计算量、访存量及硬件能力进行缩放。不同 kernel、dtype 和局部形状分别查询，不按角色复制成本，也不使用整角色或整个世界模型的实测耗时预测。

**本轮算子成本库建设已完成并正式启用。** 整程、多指标和跨硬件精度验证是独立工作，见[真机采集方案](../../PostSim多指标真机采集与论文实验方案.md)。

## 正式数据与用途

| 分区 | 数据与用途 |
|---|---|
| [operators](operators/h200_nvl) | 原有训练/生成算子继续复用，新增 333797 个拟合键；包含 PPO、MoE、视觉编码/merger/特征处理、iVideoGPT 编解码及自回归计算所需的算子实现 |
| [generation](generation/h200_nvl/sampler.json) | 2324 个 sampler 拟合形状；保留已确认的原生 sampler 聚合计费边界 |
| [communication](communication/h200_nvl) | collective 观测和参考拓扑，仅用于后端参数核对及精度验证，不查询消息耗时作为节点成本 |
| [transfer](transfer/h200_nvl) | 纯 H2D/D2H 拷贝记录，用于核对参数；运行时按字节、路径和资源竞争计算 |
| [control](control/presets.json) | 既定的事务级通用预设，同一事务跨硬件/模型复用，按真实依赖位置计费 |
| [hardware](hardware) | 成本缩放的参考硬件规格；目标服务器拓扑和链路参数由任务硬件配置提供 |

统一入口共有 **351088 个有效运行时成本键**。其中包含原有 15002 键、新增 333797 个普通算子拟合键及 2289 个 sampler 拟合键。训练 FA2、生成 FA3、融合和未融合实现保持独立；模型名仅用于恢复测量形状，不参与查询。

## 统一缩放

所有计算成本共用 `CostDatabase → PortableOperatorCosts`：按实际实现、精度和局部形状选择实测点，再按计算规模、实际字节量及目标硬件能力缩放。基准硬件的精确命中直接返回实测值；其余情况用邻近实测点估计。主要公式为：

```text
R = max(计算量 / 对应精度算力, 访存量 / 显存带宽)
T ≈ 实际调用次数 × 固定设备开销 + ρ × R
```

对一个普通算子参考点，这也可直接写成 `T目标≈t₀+(T参考实测−t₀)×R目标/R参考`。因此 `ρ` 只是实测成本归一化后的中间量，并非额外猜测的效率；多个邻近参考点时，对各点缩放结果加权。规模改变实际计算量/访存量，精度改变实际字节及相应运算路径的算力，硬件改变目标算力和带宽；固定设备开销不随理论服务量同比缩放。

单算子的调用次数为1；多张量转换/累加使用实际内核调用数。不同算子使用各自的实测系数和固定项，共用估计方法。普通算子先用同实现、精度的多规模fit点拟合非负固定项 `t₀`，再由各点计算 `ρ=(实测时间−t₀)/R`；新形状按形状及参考硬件服务量选择最多两个邻近点，加权取得局部 `ρ`。转换/累加的调用次数与数据量独立变化时，联合拟合 `T=调用次数×t₀+ρR`。`ρ` 是理论时间的修正系数，不是0–1的利用率，也不从整程误差中反推。

基准硬件、相同形状精确命中时直接使用实测值。无法分离固定项时，显式采用总成本的 roofline 比例近似，不猜固定项。模型改变重新计算形状、工作量及调用次数；硬件改变替换相应算力和带宽，保留参考实现的系数，这仍是需要独立验证的迁移假设。

## 独立验证

新增普通算子 **19656 个 dev、39182 个 holdout** 位于 [supplement](operators/h200_nvl/supplement)，分别与 fit 按 kernel/dtype/shape/sequence_lengths 完整键隔离。sampler 另有 **135 个 dev、268 个 holdout**；原有 1313 个留出点继续保留，不参与运行时查询或缩放拟合。

2026-11-09 数据验收通过并正式入库。独立 holdout 共 **40763 点**，预测无缺失，中位误差 **0.751%**、P90 **11.131%**、耗时加权误差 **2.389%**。已修正空操作锚点及启动项放大的通用边界；部分卷积、sampler、重排和视觉 Attention 仍有缩放局限，详见 [验收结论](acceptance.md)；这不等于所有实现、跨硬件或完整后训练的精度结果。原始测量、采集环境、重复样本及容量记录保存在 `.artifacts/cost_collection`，不会因为统一参考硬件标签而改写原始实验记录。未实测的超出单卡容量角点不伪造数据。

## 参数来源与审查边界

**带宽、容量、拓扑及通信延迟等目标硬件信息属于仿真输入，不能藏在通用事务预设中。** 通信/搬运观测用于核对硬件或后端配置，不作为框架内部的逐消息补差表。

| 参数类别 | 来源与处理 |
|---|---|
| GPU算力、HBM带宽/容量，CPU容量/内存带宽 | `configs/hardware/*.json`；成本库中的hardware只描述参考设备 |
| GPU链路带宽/传播延迟、PCIe路径与共享容量 | 硬件配置的 `interconnect` / `transfer_resources`，由原生通信及搬运模型消费 |
| 生成collective有效参数及endpoint | 按既定约定保存在LLMServingSim的目标设备 `hardware.yaml`；H200两卡AR/AG系数仅在组及物理边匹配时生效；未指定的字段允许沿用公开的后端默认 |
| SimCCL算法选项、ns-3协议参数及FlowSim选择 | 硬件的后端配置；通用Ring步骤等为算法规则，不另建逐负载延迟表 |
| 架构、dtype、并行度、batch、长度、KV预算、冻结和规划次数 | 任务描述及verl派生信息，不是内部校准项 |
| GPU固定项与局部 `ρ` | 算子fit数据自动计算；属于成本缩放，不是CPU管理事务预设 |
| 通用事务延迟 | `control/presets.json` 的23项；同事务跨硬件/模型共用，允许有依据地校准 |
| 缺测实现的工程效率/启动项 | 仅显式 `estimated` 入口启用，默认0.35计算效率、0.5访存效率、2 μs启动；正式库不默认使用 |

2026-11-09重新核实并更正此前审查：ASTRA模板虽写 `local-mem-bw=768 GB/s`，正式配置生成**原本已由目标GPU的 `npu_mem.mem_bw` 覆盖**，H200实际为4800 GB/s；此前“未接通”的判断遗漏了后端已有赋值。本次仅移除整数截断，保留小数带宽输入，不改变H200现有通信参数。endpoint未指定时继续采用上游10 ns，H200明确配置的1.3 μs保持不变；默认继承是允许的行为。详见[参数检查](../../.artifacts/cost_collection/parameter_review.md)。

## 计费边界与控制预设

- 正式仿真仅指定硬件与任务描述；环境默认定位本目录的 `cost_database.json`。GPU 计算读取局部算子/保留的 sampler 成本，主要存储由结构和依赖计算。
- 训练执行与通信使用 SimAI/FlowSim，ns-3 保留为通信精度对照。生成计算/调度复用 LLMServingSim；通信参数在该后端 `hardware.yaml` 中生效。
- 计算测量不包含通信、主机搬运、CPU 提交或依赖等待；这些由对应模型分别计费。通信、transfer 子库不作为附加运行时查表延迟。
- CUDA Graph 按实际 padding/请求尺寸使用参考算子成本，不额外乘统一加速系数。优化库与内核实现的差异仍需独立精度验证。
- [estimated](estimated/README.md) 是显式估算入口，继续引用正式测量库；仅在已声明缺失实现时提供结构化估计，不把估算标成实测，也不自动扩大正式支持范围。

控制文件保存 **23项已确认的通用事务预设**，不是按硬件/模型查整角色耗时的实测表。同一事务跨模型和硬件共用数值，不同事务可以不同；完整数值见 [presets.json](control/presets.json)。

| 参数组 | 插入位置与计费边界 |
|---|---|
| `preparation.operator_submit/autograd_submit` | 前向、本地操作、反向或重算的组织/提交；不含GPU内核 |
| `parameter_prepare/reference_copy_prepare/gradient_pack_prepare` | 参数、reference搬运及梯度打包的准备；实际传输、转换、打包另计 |
| `optimizer_state_prepare/optimizer_workspace_prepare` | 首次状态创建和优化器工作区准备；不含初始化/Adam内核及等待 |
| `role_io.*` | 前向/更新的输入组织和结果收集，按对应调用边界执行 |
| `generation.batch_prepare/submit` | 实际生成批次准备和提交，保留已提交工作的重叠 |
| `management.sleep/actor_cache_release/wake_weights/wake_kv` | 对应休眠、交还和唤醒事务；数据就绪等待由依赖产生 |
| `management.publication_*` | 发布分桶、IPC分发、逐参数提交及收尾，不替代整段发布 |
| `rule_score/advantage` | 规则评分20 ms、通用优势整理100 ms；PPO GAE/returns另按CPU工作量估计 |

通信、拷贝的整调用观测不能校准这些主机服务。只在能分离独立服务且有明确依据时调整预设，不按整程残差补常数。已采参数核对数据与结论见[参数检查](../../.artifacts/cost_collection/parameter_review.md)。

## 采集记录与后续补充

本轮133组、395327个新增成本键已完整回传；正式库只接收fit，dev/holdout继续独立。公共算子覆盖稠密/PPO/MoE及视觉、视频内部计算；sampler覆盖原生vLLM V2的既定采样契约（temperature=0.7、top-k=20、top-p=0.8）。完整形状范围见[清单覆盖](../../.artifacts/cost_collection/plans/full_scale/coverage.md)，不把超过单卡容量的未测形状计入覆盖。

原始计算记录位于 `.artifacts/cost_collection/runs/full_scale/gpu1_h200/`，本地通信/搬运依据位于 `runs/full_scale/local_h200_nvl_gpu0_1/`。工具与命令见[采集说明](../../.artifacts/cost_collection/README.md)，属于独立实验工具，不纳入PostSim运行依赖。远程结果、日志与临时目录已在完整回传后清理，多指标仍需复用的环境保留。

后续扩库继续按实现、dtype、实际局部形状和序列组成去重，不能把重复计时计为新点。预热和预分配在计时外完成，保留至少3组独立观测；进程/显存查询放在组间，不在计时期间高频监测。fit/dev/holdout分开保存，原始数据不改写；通信、搬运和完整组件观测不转成运行时耗时表。
