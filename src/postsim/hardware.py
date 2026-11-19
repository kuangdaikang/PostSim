"""Public GPU capabilities used by portable device-compute estimates.

Rates are bytes/second and dense operations/second, never sparse peak rates.
CPU, PCIe and collective resources are deliberately outside this roofline.
Execution efficiency is one positive relative hardware multiplier, with the
reference GPU normalized to 1; it is not a utilization percentage.
"""
from dataclasses import dataclass
import json
import math
from pathlib import Path


@dataclass(frozen=True)
class GPUHardware:
    name: str
    memory_bandwidth_bytes_per_s: float
    compute_flops_per_s: dict[str, float]
    source: str = ""
    execution_efficiency: float = 1.0

    def __post_init__(self):
        rates = [self.memory_bandwidth_bytes_per_s, *self.compute_flops_per_s.values(),
                 self.execution_efficiency]
        if not self.name or not self.compute_flops_per_s or any(not math.isfinite(v) or v <= 0 for v in rates):
            raise ValueError("GPU capabilities need a name and positive finite rates/efficiency")

    @classmethod
    def from_dict(cls, data):
        rates = dict(data["compute_flops_per_s"])
        if data.get("compute_capability") == 9.0 and "bf16_tensor" in rates:
            # Hopper's warp-level MMA reaches 2/3 of its WGMMA peak.
            # Explicit instruction-path specifications take precedence.
            rates.setdefault("bf16_tensor_mma_sync", rates["bf16_tensor"] * 2 / 3)
        return cls(data["name"], data["memory_bandwidth_bytes_per_s"],
                   rates, data.get("source", ""), data.get("execution_efficiency", 1.0))

    @classmethod
    def from_path(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text()))

    def compute_rate(self, compute_path):
        if compute_path in self.compute_flops_per_s:
            return self.compute_flops_per_s[compute_path]
        if compute_path == "bf16_tensor_mma_sync":
            return self.compute_flops_per_s["bf16_tensor"]
        raise KeyError(compute_path)

    def roofline_ns(self, flops, memory_bytes, compute_path):
        compute_ns = flops / self.compute_rate(compute_path) * 1e9 if flops else 0
        memory_ns = memory_bytes / self.memory_bandwidth_bytes_per_s * 1e9
        return max(compute_ns, memory_ns)
