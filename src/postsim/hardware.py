"""Public GPU capabilities used by portable device-compute estimates.

Rates are bytes/second and dense operations/second, never sparse peak rates.
CPU, PCIe and collective resources are deliberately outside this roofline.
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

    def __post_init__(self):
        rates = [self.memory_bandwidth_bytes_per_s, *self.compute_flops_per_s.values()]
        if not self.name or not self.compute_flops_per_s or any(not math.isfinite(v) or v <= 0 for v in rates):
            raise ValueError("GPU capabilities need a name and positive finite bandwidth/compute rates")

    @classmethod
    def from_dict(cls, data):
        return cls(data["name"], data["memory_bandwidth_bytes_per_s"],
                   dict(data["compute_flops_per_s"]), data.get("source", ""))

    @classmethod
    def from_path(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text()))

    def roofline_ns(self, flops, memory_bytes, compute_path):
        compute_ns = flops / self.compute_flops_per_s[compute_path] * 1e9 if flops else 0
        memory_ns = memory_bytes / self.memory_bandwidth_bytes_per_s * 1e9
        return max(compute_ns, memory_ns)
