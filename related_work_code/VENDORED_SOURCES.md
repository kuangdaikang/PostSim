# 第三方源码与版本

本目录直接收录 PostSim 使用的源码快照。点击组件名可查看仓库内源码，点击提交号可查看引入时的上游版本。PostSim 在此基础上的适配见[源码改动说明](LOCAL_MODIFICATIONS.md)。

## 训练执行与通信

| 组件 | 上游版本 | 许可证 |
|---|---|---|
| [SimAI](simai/) | aliyun/SimAI · [`a57d765c54`](https://github.com/aliyun/SimAI/commit/a57d765c5478f319c5f5ab6fdc53f9cc7f461743) | [Apache-2.0](simai/LICENSE) |
| [SimCCL](simai/SimCCL/) | aliyun/SimCCL · [`fd7cd57d16`](https://github.com/aliyun/SimCCL/commit/fd7cd57d16f9bd42e3ccb70911c977e18ec294b9) | [Apache-2.0](simai/SimCCL/LICENSE) |
| [AICB](simai/aicb/) | aliyun/aicb · [`23eec3c48c`](https://github.com/aliyun/aicb/commit/23eec3c48ca2d2d93dd888a4c7b22ab4421e782f) | [Apache-2.0](simai/aicb/License) |
| [ns-3-alibabacloud](simai/ns-3-alibabacloud/) | aliyun/ns-3-alibabacloud · [`3e0c7c1bfb`](https://github.com/aliyun/ns-3-alibabacloud/commit/3e0c7c1bfbbe9f77890ddcf5e5b9c79fc6dd7437) | [GPLv2](simai/ns-3-alibabacloud/LICENSE) |
| [FlowSim](simai/astra-sim-alibabacloud/astra-sim/network_frontend/flowsim/) | liecn/SimAI · [`446d78dbc0`](https://github.com/liecn/SimAI/commit/446d78dbc07d2a6f7e4ef96a250a13ca0c4c2042) | [Apache-2.0](https://github.com/liecn/SimAI/blob/446d78dbc07d2a6f7e4ef96a250a13ca0c4c2042/LICENSE) |

SimAI 同一提交还包含采用 MIT 许可证的 [ASTRA-sim AlibabaCloud](simai/astra-sim-alibabacloud/LICENSE) 和 [Vidur AlibabaCloud](simai/vidur-alibabacloud/LICENSE)。FlowSim 流级核心单独引自 liecn/SimAI，其余 SimAI 组件仍以上表的阿里云版本为基础。

## 生成与推理

| 组件 | 上游版本 | 许可证 |
|---|---|---|
| [LLMServingSim](llmservingsim/) | casys-kaist/LLMServingSim · [`b09c7aaab4`](https://github.com/casys-kaist/LLMServingSim/commit/b09c7aaab4b072d73136641841cc2688616c49eb) | [MIT](llmservingsim/LICENSE) |
| [ASTRA-sim](llmservingsim/astra-sim/) | casys-kaist/astra-sim · [`d3d068f405`](https://github.com/casys-kaist/astra-sim/commit/d3d068f4050a2fb9a7538cc671a982152c2ba9b7) | [MIT](llmservingsim/astra-sim/LICENSE) |
| [Chakra](llmservingsim/astra-sim/extern/graph_frontend/chakra/) | casys-kaist/chakra · [`5e6e9b2843`](https://github.com/casys-kaist/chakra/commit/5e6e9b28438bc1899105dbdd68eed4cf61bee6fd) | [Apache-2.0](llmservingsim/astra-sim/extern/graph_frontend/chakra/LICENSE.md) |
| [解析网络后端](llmservingsim/astra-sim/extern/network_backend/analytical/) | casys-kaist/astra-network-analytical · [`5dc02322f0`](https://github.com/casys-kaist/astra-network-analytical/commit/5dc02322f04ac42fcfbb5304d5f7f2fa20d25e3e) | [MIT](llmservingsim/astra-sim/extern/network_backend/analytical/LICENSE) |
| [解析内存后端](llmservingsim/astra-sim/extern/memory_backend/analytical/) | casys-kaist/astra-memory-analytical · [`62313ef09a`](https://github.com/casys-kaist/astra-memory-analytical/commit/62313ef09abaf6a9764d13e2684ca61247def14b) | [MIT](llmservingsim/astra-sim/extern/memory_backend/analytical/LICENSE) |
| [yaml-cpp](llmservingsim/astra-sim/extern/network_backend/analytical/extern/yaml-cpp/) | jbeder/yaml-cpp · [`3d2888cc8a`](https://github.com/jbeder/yaml-cpp/commit/3d2888cc8a45da2f420454ad728cdfad01a3d54f) | [MIT](llmservingsim/astra-sim/extern/network_backend/analytical/extern/yaml-cpp/LICENSE) |
| [fmt](llmservingsim/astra-sim/extern/helper/fmt/) | fmtlib/fmt · [`7e73566ce7`](https://github.com/fmtlib/fmt/commit/7e73566ce7bd3617cd4b14a2e3a19a2a30b524c7) | [MIT（含例外条款）](llmservingsim/astra-sim/extern/helper/fmt/LICENSE) |
| [spdlog](llmservingsim/astra-sim/extern/helper/spdlog/) | gabime/spdlog · [`63f0875000`](https://github.com/gabime/spdlog/commit/63f0875000bf90867aa7c76a831bd834cb7d4b5e) | [MIT](llmservingsim/astra-sim/extern/helper/spdlog/LICENSE) |

## 工作流与模型

| 组件 | 上游版本 | 许可证 |
|---|---|---|
| [verl](verl/) | verl-project/verl · [`1876b06d0a`](https://github.com/verl-project/verl/commit/1876b06d0a3e4e71e06230be10af14492ca8a75b) | [Apache-2.0](verl/LICENSE) |
| [iVideoGPT](ivideogpt/) | thuml/iVideoGPT · [`d601d5cac9`](https://github.com/thuml/iVideoGPT/commit/d601d5cac9e96c6aa0c17cb37ed6a7c7ca1fb210) | [MIT](ivideogpt/LICENSE) |
| [Megatron Bridge](megatron_bridge/) | [NVIDIA-NeMo/Megatron-Bridge](https://github.com/NVIDIA-NeMo/Megatron-Bridge) 0.5.2 | [Apache-2.0](megatron_bridge/LICENSE) |

Megatron Bridge 的 Python 源码来自 verl 发布的软件包，与 Megatron Core 0.18.0 配套使用，详情见[版本说明](megatron_bridge/SOURCE.md)。verl 的版权声明见 [Notice.txt](verl/Notice.txt)。iVideoGPT 保留上游实现，供动作条件生成与视频编解码建模使用。

## 对照工具补丁

以下提交是[对照工具补丁](LOCAL_MODIFICATIONS.md#对照工具补丁)的适用基准。

- ReaLHF · [`be75fce9931acb9298270fdda08fdca46b6ee8ba`](https://github.com/openpsi-project/ReaLHF/commit/be75fce9931acb9298270fdda08fdca46b6ee8ba)
- SimAI Analytical · [`a57d765c5478f319c5f5ab6fdc53f9cc7f461743`](https://github.com/aliyun/SimAI/commit/a57d765c5478f319c5f5ab6fdc53f9cc7f461743)

## 许可范围

[PostSim 的 Apache-2.0 许可证](../LICENSE)适用于项目自有代码。上表列出各组件的主要许可证，子目录和源文件中的独立许可、版权声明及例外条款仍然适用。[ns-3 仿真代码](simai/ns-3-alibabacloud/simulation/LICENSE)采用 GPLv2。分发包含该代码的组合程序时，需要单独核对所链接组件的许可兼容性。
