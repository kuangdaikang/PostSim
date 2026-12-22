# 算子成本模型

训练、生成、视觉编码和世界模型通过同一套接口查询计算成本。PostSim 根据算子实现、数值精度和设备上的局部形状匹配参考测量。即使输入形状相同，不同注意力内核或不同融合方式也应分别提供成本。

## 成本数据接口

完整仿真需要通过 `--cost-database` 指定成本库入口。下表列出 [CostDatabase.from_path](../src/postsim/cost_database.py) 读取的主要字段。相对路径以引用它们的配置所在目录为基准。

| 字段 | 用途 |
|---|---|
| `baseline_hardware` | 参考设备的算力、带宽和相对执行效率 |
| `operators.tables` | 按实现和形状索引的算子测量 |
| `operators.serving_profiles` | 至少一组生成算子数据及对应模型结构与 TP 设置 |
| `operators.baseline_attention_implementation`、`operators.attention_source` | 生成注意力实现与来源 |
| `generation.sampler` | 与生成采样设置匹配的采样成本 |
| `control.presets` | 主机提交、准备和管理事务的服务时间，单位为 ns |

合并时，同一成本键的耗时必须一致。生成数据需使用一致的运行时前缀与采样实现。通过 `reference_database` 引用基准库时，可用 `operator_estimates` 和 `communication_estimates` 显式指定估算参数。

## 跨硬件与形状缩放

[计算成本估算器](../src/postsim/costs.py)对参考设备上的精确匹配直接使用测量值。对于其他形状、精度或硬件，估算器选取相邻参考点，分别缩放后加权。对单次调用、单个参考点，主要关系为：

```text
R = max(计算量 / 对应精度算力, 访存量 / 显存带宽)
T目标 ≈ t₀ + (T参考 − t₀) × R目标 / R参考 × e参考 / e目标
```

其中 `t₀` 是每次调用的固定设备开销，`e` 是硬件描述中的 `execution_efficiency`。多次调用按实际次数计入固定开销。若无法可靠分离固定项，估算器会按整体设备时间缩放。

集合通信由后端根据消息、通信组和拓扑模拟。主机与 GPU 间的搬运按字节量、链路和共享资源计算。主机管理事务在对应依赖位置计费，实际等待时间由执行顺序和资源竞争决定。
