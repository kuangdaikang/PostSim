# 按改动选择测试

`tests/` 只保留 PostSim 当前运行路径的合同与机制回归。成本采集检查放在研究目录的 `.artifacts/cost_collection/checks/`；真机观测和精度统计检查放在 `.artifacts/validation_tools/checks/`，不随框架日常修改执行。

**每次只跑改动直接影响的模块或用例。** 文档、记录和数据归档不运行仿真；单个行为修改不运行全套。示例：

```bash
CUDA_VISIBLE_DEVICES= PYTHONPATH=src:tests \
  ../.venvs/llmservingsim/bin/python -m unittest test_training -v

# 只改变反向预取依赖时，可进一步限定到这一项。
CUDA_VISIBLE_DEVICES= PYTHONPATH=src:tests \
  ../.venvs/llmservingsim/bin/python -m unittest \
  test_training.OperatorTests.test_backward_prefetch_can_overlap_current_unit_without_skipping_readiness -v
```

| 改动 | 必要检查 |
|---|---|
| 任务、硬件、拓扑输入 | `test_configuration`；改变真实配置转换时才运行 `test_verl_source` |
| FSDP2 训练和准备依赖 | `test_training`、`test_preparation` 中对应行为 |
| Megatron / MoE 训练 | `test_megatron` 中对应项；状态精度/CPU reference 改动用 `test_megatron_precision`、`test_megatron_state_precision` |
| 生成 DP/TP/EP、分块和视觉 | `test_generation_dp` 中对应项；通信配置变化用 `test_serving_hardware` |
| PD 部署、请求 KV 交接与双侧发布 | `test_generation_pd`；同时选取 `test_generation_dp` 的合置稠密/MoE回归，视觉 PD 用 `test_generation_pd_vision`，并保留合置视觉检查 |
| 冻结视觉、权重发布 | 视觉结构与算子键用 `test_vision`；训练存活和冻结用 `test_frozen_vision`；发布用 `test_publication` 中对应项 |
| 神经奖励模型 | `test_pooling` 核对分类内核；`test_reward` 核对共同时间线和一级休眠 |
| 原生执行与资源调度 | `test_simai_dag`、`test_transfer_resources`；只改 FlowSim 核心时用 `test_flowsim` |
| 存储账本 | `test_state`；改变分配/释放合同后补一个受影响的原生角色用例 |
| 成本读取、缩放和覆盖 | 预检去重用 `test_cost_precheck`；读取与估算用 `test_cost_database`、`test_portable_costs`、`test_serving_costs`、`test_estimated_costs`、`test_ppo_costs` 中对应项 |
| 固定世界模型规划 | 结构/codec算子用 `test_world_model`；输入规则用 `test_planning_input`；原生生成展开、多副本依赖、合置/PD 策略和释放用 `test_planning` |
| 完整同步工作流 | GRPO 用 `test_portable_grpo`；PPO 用 `test_ppo`；不重复运行所有角色集成 |
| 报告与指标 | `test_report`；改变正式输出接线时加一个受影响的整程用例 |

只有修改共同执行合同或多个组件接口时，才选择相关整程检查；版本收束需要全套时再显式运行。不得因为“更新了代码”就默认执行整套或上游仓库测试。

原生执行检查需要已编译的 SimAI、ASTRA 和 Chakra，但只使用 CPU。`test_verl_source` 仅在设置 `POSTSIM_VERL_PYTHON` 时启动真实 verl CPU 准备；Megatron 真实 hook 检查使用 `POSTSIM_MEGATRON_PYTHON`。它们不加载模型权重。依赖不足导致的跳过不代表通过。

共享小型输入集中在 `fixtures.py`，常规整程检查只替代 verl 的配置准备调用，之后的配置转换、原生后端及状态管理仍走正式路径。新增测试应对应当前合同或已发现的错误；同一路径的重复 smoke、历史里程碑及采集脚本检查不再加入这里。
