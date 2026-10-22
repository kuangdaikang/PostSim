# Vendored source baselines

Source snapshots are managed by the PostSim repository, including initialized dependencies and local adaptations. Upstream licenses are retained. Local changes are documented in [LOCAL_MODIFICATIONS.md](LOCAL_MODIFICATIONS.md).

| Path | Upstream | Baseline commit |
|---|---|---|
| `simai` | https://github.com/aliyun/SimAI.git | `a57d765c5478f319c5f5ab6fdc53f9cc7f461743` |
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

Nested `.git` and `.gitmodules` metadata was moved to the local workspace `.artifacts/source_git_metadata/20261022_postsim_vendor/`; it is not required to use these snapshots. These directories are not Git submodules. Uninitialized, unused optional submodules are not supplied.
