# PostSim

PostSim（Post-Training Simulator）模拟大模型后训练的工作流、主要计算与通信、状态驻留和容量约束。框架与具体仿真后端分离，当前贯通同步 GRPO：生成、休眠、评分、old-logprob、reference、优势处理、更新与权重发布。

当前版本为 0.3.0。功能闭环和跨硬件成本接口已接通，端到端与跨硬件精度仍待验证。主要支持已适配的 Qwen3/Llama 类稠密模型、FSDP2 训练及 TP 生成；不宣称支持任意模型、异步执行或跨后端并发争用。

## 仓库内容与提交范围

| 路径 | 内容 | Git 管理 |
|---|---|---|
| `src/postsim/` | 核心、后端适配器、工作展开与实验采集工具 | 提交 |
| `tests/`、`examples/` | 自动化测试、示例和采集配置 | 提交 |
| `profiles/` | 当前算子、生成、通信基准及硬件描述，JSON/CSV 原生格式 | 提交，补测后持续更新 |
| `tools/` | 后端构建及集成检查脚本 | 提交；旧 Git checkout 调研脚本 `audit_sources.py` 本地忽略 |
| `related_work_code/` | SimAI、LLMServingSim、verl 及必要依赖与本地改动 | 仅提交实际调用的源码快照，其他参考实现忽略 |
| `pyproject.toml`、`README.md`、`.gitignore` | 包配置和仓库入口 | 提交 |
| `validation/` | 历史先导、校准结论与原开发说明 | 本地保留，忽略 |
| `跨硬件与跨模型迁移改造方案.md` | 阶段性迁移设计记录 | 本地保留，忽略 |
| 缓存、虚拟环境、构建及运行输出 | 可重建产物或大规模原始数据 | 忽略 |

`.gitignore` 不排除基准库中的 JSON、CSV 或通信拓扑。历史证据与研究文档不参与正式成本读取，不因本次整理而删除。

## 执行结构

- `workflow.py`、`workload.py`：本次运行的样本长度、奖励、组和 epoch/minibatch 顺序，以及同步阶段规则。
- `training.py`、`policy.py`、`publication.py`：主要算子、FSDP2 通信和权重发布；按角色生成执行 DAG。
- `preparation.py`：在具体事务处插入预设 host 服务，区分 CPU 提交与 GPU 完成，保留已提交工作的重叠。
- `state.py`、`training_state.py`、`execution.py`：主要存储、容量准入、读写就绪及释放；由原生节点回调推进。
- `backends/simai_dag.py`：原生 SimAI＋SimCCL/ns-3 执行训练、必要前向和发布；`backends/llmservingsim.py` 使用 LLMServingSim＋ASTRA 执行生成。
- `backends/synchronous.py`、`runner.py`：同步阶段时间与状态协调，不另建 Python 事件内核。

计算成本依据基准工作量和目标硬件能力缩放；搬运按数据量、路径与共享带宽估算；集合通信使用原生后端。CPU/VMM 仅按事务预设成本，不要求目标硬件实测，也不展开 allocator 内部。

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
├── .venvs/                  # 现有 llmservingsim、verl_probe 环境
└── paper/
    ├── related_work/        # 论文 PDF
    └── dac2027/
        ├── background/
        ├── proposal/
        └── template/
```

运行配置显式指定后端位置；原生测试和检查工具从仓库内 `related_work_code/` 寻找源码，构建产物与虚拟环境仍按上述工作区布局定位。**后端包含项目所需的本地扩展，上游原版不能直接替代。** 这些改动随本仓库管理，见[提交范围与依赖说明](related_work_code/README.md)、[基线版本](related_work_code/VENDORED_SOURCES.md)及[本地修改记录](related_work_code/LOCAL_MODIFICATIONS.md)。

## 运行与检查

使用已有本地环境进行 CPU 测试，不占用 GPU：

```bash
CUDA_VISIBLE_DEVICES= PYTHONPATH=src:tests \
  ../.venvs/llmservingsim/bin/python -m unittest discover -s tests -v
```

需要 verl 的 CPU/meta 检查另用 `POSTSIM_VERL_PYTHON` 指定其解释器；缺少后端的测试可能跳过，不能把跳过计为已验证。

最小示例检查同步依赖，使用合成耗时，不代表真实后训练精度：

```bash
CUDA_VISIBLE_DEVICES= PYTHONPATH=src \
  ../.venvs/llmservingsim/bin/python -m postsim run \
  --config examples/sync_fixture.json --output outputs/sync_fixture
```

完整迁移配置与 CPU 联合运行见 [test_portable_grpo.py](tests/test_portable_grpo.py)：使用 H200 基准估算合成单层 Llama/A100，检查完整 GRPO、状态和版本，属于功能验证。

正式运行需要模型结构、目标硬件及拓扑、本次工作负载、基准库和执行策略。`fsdp2-source` 在 CPU 上检查真实 verl 分批与模型 meta 布局，无需加载模型权重；各子命令参数通过 `python -m postsim <命令> --help` 查看。配置中的文件路径相对于配置文件目录解析。

## 基准与研究资料

当前成本数据及扩充规则见 [profiles/README.md](profiles/README.md)，下一轮采集安排见 [补测计划](profiles/基准库补测计划.md)。当前库直接参与仿真，原始日志和 trace 留在工作区 `.artifacts/`；补测不会自动覆盖数据库。

工作区中的 `validation/`、迁移方案及 `../paper/dac2027/` 是本地研究资料，不随本仓库提交。旧 README 的实验过程与命令保存在 `validation/历史开发说明.md`，不作为当前运行入口。
