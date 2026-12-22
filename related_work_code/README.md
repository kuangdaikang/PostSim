# PostSim 后端与模型源码

PostSim 使用下列源码快照。各组件的上游版本和许可证见[源码记录](VENDORED_SOURCES.md)，适配接口和执行逻辑见[改动说明](LOCAL_MODIFICATIONS.md)。

| 组件 | 在 PostSim 中的用途 |
|---|---|
| [SimAI](simai/) | 执行训练、前向和权重发布任务，由 SimCCL 和 FlowSim 模拟通信 |
| [LLMServingSim](llmservingsim/) | 调度生成请求、管理 KV、展开推理图，使用配套的 ASTRA 和 Chakra |
| [verl](verl/) | 在 CPU 上解析同步 GRPO/PPO 配置，确定参数布局与微批 |
| [Megatron Bridge](megatron_bridge/) | 转换 Megatron 模型配置和参数映射 |
| [iVideoGPT](ivideogpt/) | 为动作条件预测和视频编解码提供模型结构与执行规则 |

## 构建后端

在 PostSim 仓库根目录运行以下命令。为 SimAI 指定一个尚不存在的构建目录。构建脚本会打印可用于 `--simai-binary` 的路径，默认网络后端为 FlowSim。

```bash
python tools/build_simai_ns3.py --repository related_work_code/simai --output build/simai
```

在用于生成仿真的 Python 环境中运行[编译脚本](llmservingsim/scripts/compile.sh)。该脚本使用 `pip3` 安装配套 Chakra，再编译 ASTRA 的解析后端。

```bash
bash related_work_code/llmservingsim/scripts/compile.sh
```

训练与生成使用同一份[硬件拓扑](../configs/README.md#硬件配置)。计算时间由[算子成本模型](../profiles/README.md)提供。使用上述源码中的 PostSim 接口时，请确保加载的是同一版本构建出的后端。
