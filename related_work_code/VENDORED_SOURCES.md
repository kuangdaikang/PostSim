# Vendored source baselines

Source snapshots are managed by the PostSim repository, including initialized dependencies and local adaptations. Upstream licenses are retained. Local changes are documented in [LOCAL_MODIFICATIONS.md](LOCAL_MODIFICATIONS.md).

| Path | Upstream | Baseline commit |
|---|---|---|
| `simai` | https://github.com/aliyun/SimAI.git | `a57d765c5478f319c5f5ab6fdc53f9cc7f461743` |
| `simai/.../network_frontend/flowsim/` (compiled upstream flow core) | https://github.com/liecn/SimAI/tree/446d78dbc07d2a6f7e4ef96a250a13ca0c4c2042/astra-sim-alibabacloud/astra-sim/network_frontend/flowsim | `446d78dbc07d2a6f7e4ef96a250a13ca0c4c2042`; core source with clock/correctness adaptations; not a SimAI version replacement |
| `simai/ns-3-alibabacloud` | https://github.com/aliyun/ns-3-alibabacloud | `3e0c7c1bfbbe9f77890ddcf5e5b9c79fc6dd7437` |
| `simai/SimCCL` | https://github.com/aliyun/SimCCL | `fd7cd57d16f9bd42e3ccb70911c977e18ec294b9` |
| `simai/aicb` | https://github.com/aliyun/aicb | `23eec3c48ca2d2d93dd888a4c7b22ab4421e782f` |
| `llmservingsim` | https://github.com/casys-kaist/LLMServingSim.git | `b09c7aaab4b072d73136641841cc2688616c49eb` |
| `llmservingsim/astra-sim` | https://github.com/casys-kaist/astra-sim.git | `d3d068f4050a2fb9a7538cc671a982152c2ba9b7` |
| `llmservingsim/astra-sim/extern/network_backend/analytical` | https://github.com/casys-kaist/astra-network-analytical.git | `5dc02322f04ac42fcfbb5304d5f7f2fa20d25e3e` |
| `llmservingsim/astra-sim/extern/network_backend/analytical/extern/yaml-cpp` | https://github.com/jbeder/yaml-cpp.git | `3d2888cc8a45da2f420454ad728cdfad01a3d54f` |
| `llmservingsim/astra-sim/extern/graph_frontend/chakra` | https://github.com/casys-kaist/chakra.git | `5e6e9b28438bc1899105dbdd68eed4cf61bee6fd` |
| `llmservingsim/astra-sim/extern/helper/fmt` | https://github.com/fmtlib/fmt.git | `7e73566ce7bd3617cd4b14a2e3a19a2a30b524c7` |
| `llmservingsim/astra-sim/extern/helper/spdlog` | https://github.com/gabime/spdlog.git | `63f0875000bf90867aa7c76a831bd834cb7d4b5e` |
| `llmservingsim/astra-sim/extern/memory_backend/analytical` | https://github.com/casys-kaist/astra-memory-analytical.git | `62313ef09abaf6a9764d13e2684ca61247def14b` |
| `verl` | https://github.com/verl-project/verl.git | `1876b06d0a3e4e71e06230be10af14492ca8a75b` |
| `megatron_bridge` | https://github.com/NVIDIA-NeMo/Megatron-Bridge | Python source from verl's official `megatron_bridge-0.5.2-py3-none-any.whl`, paired with Core `core_v0.18.0`; exact wheel source in [SOURCE.md](megatron_bridge/SOURCE.md) |
| `ivideogpt` | https://github.com/thuml/iVideoGPT.git | `d601d5cac9e96c6aa0c17cb37ed6a7c7ca1fb210`; unchanged action-conditioned Transformer and video-tokenizer reference; weights are not vendored |

Nested `.git` and `.gitmodules` metadata was moved to the local workspace `.artifacts/source_git_metadata/20261022_postsim_vendor/`; it is not required to use these snapshots. These directories are not Git submodules. Uninitialized, unused optional submodules are not supplied.

The unchanged iVideoGPT snapshot was added on 2026-11-06; its Git metadata is retained separately in `.artifacts/source_git_metadata/20261106_ivideogpt/`. Only its source and upstream small examples are included, not checkpoint weights or a new Python environment.

## Independent comparison checkouts

These local repositories are explicitly ignored by PostSim Git. ReaL and SimAI＋LLMServingSim supply the two selected baselines; RLinf is retained only for historical reference. They are not replacements for the adapted runtime vendors above. Updated on 2026-11-19. Evaluation permits existing operator data, synthesized inputs, configuration/interface adaptation and correctness repairs while preserving each tool's estimation, scheduling, resource and workflow models. Missing phases and new PostSim modeling mechanisms must not be added. The current input rules are maintained in [BASELINE_PROTOCOL.md](BASELINE_PROTOCOL.md); results are in [the DAC2027 comparison](../../.artifacts/experiments/dac2027/baselines/comparison.md).

| Path | Upstream | Checkout commit | Purpose |
|---|---|---|---|
| `realhf` | https://github.com/openpsi-project/ReaLHF.git | `be75fce9931acb9298270fdda08fdca46b6ee8ba` | Apply [sync](realhf_sync_fix.patch), [parameter/residency](realhf_capacity_fix.patch), [bandwidth](realhf_bandwidth_fix.patch) and [parameter-family](realhf_parameter_family_fix.patch) fixes; target effective-layer/storage inputs retain the original scheduler and DP/TP planner |
| `rlinf` | https://github.com/RLinf/RLinf.git | `39a89e3f68e2b56b771437cb0b659ac6d6c77f2e` | Historical `toolkits/auto_placement` worker-level estimator; excluded from current baselines |
| `simai_baseline` | https://github.com/aliyun/SimAI.git | `a57d765c5478f319c5f5ab6fdc53f9cc7f461743` | Independent Analytical training model with the [single-node DP correctness repair](simai_analytical_local_dp_fix.patch) |
| `llmservingsim_baseline` | https://github.com/casys-kaist/LLMServingSim.git | `b09c7aaab4b072d73136641841cc2688616c49eb` | Independent serving model with the [explicit synthetic MoE input interface](llmservingsim_synthetic_moe_input.patch) and its own hardware configuration |

These checkouts retain their own Git metadata. Required SimAI and LLMServingSim dependencies were initialized at their recorded gitlink commits for the comparison builds. Formal predictions retain the original SimAI Analytical and LLMServingSim/ASTRA/Chakra modeling paths with the repairs and input-interface change listed above; PostSim's event/state extensions are not used. The separate ns-3 diagnostic build has two compatibility guards, documented in [LOCAL_MODIFICATIONS](LOCAL_MODIFICATIONS.md), and contributes no formal predictions.
