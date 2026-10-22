"""Measured operator costs, with explicit, bounded shape scaling."""
import json
import math
from pathlib import Path
import re

from .hardware import GPUHardware
from .operator_work import operator_work


def _key(entry):
    return (entry["kernel"], entry["dtype"], tuple(entry["shape"]),
            tuple(entry.get("sequence_lengths", ())))


def _scale_feature(key, scaling):
    kernel, dtype, shape, lengths = key
    if scaling == "tokens":
        axis = 2 if kernel == "gemm_tn" else 0
        return (kernel, dtype, shape[:axis] + shape[axis + 1:]), shape[axis]
    if scaling == "attention":
        if not lengths or sum(lengths) != shape[0]:
            raise ValueError("Attention scaling needs the packed sequence lengths")
        return (kernel, dtype, shape[1:]), sum(n * (n + 1) // 2 for n in lengths)
    raise ValueError(f"Unknown scaling rule: {scaling}")


class OperatorCostTable:
    """Dictionary-compatible nanosecond costs for one GPU and software stack.

    Exact measurements win. Interpolation holds non-token dimensions fixed
    between measured work anchors; extrapolation uses the declared ratio range.
    Backward kernels and GEMM orientations have independent entries.
    """
    def __init__(self, hardware, entries, *, software=""):
        self.hardware, self.software = hardware, software
        self.entries = {}
        self.scalable = []
        for raw in entries:
            entry = dict(raw)
            key = _key(entry)
            if (not hardware or not key[0] or key[1] not in ("bf16", "fp32", "int64", "uint8")
                    or not key[2] or any(type(n) is not int or n < 1 for n in (*key[2], *key[3]))):
                raise ValueError("Costs need hardware, kernel, dtype and positive integer dimensions")
            if type(entry["duration_ns"]) is not int or entry["duration_ns"] < 1 or not entry["source"]:
                raise ValueError("Costs need positive integer nanoseconds and a measurement source")
            scaling = entry.get("scaling", "none")
            if scaling != "none":
                feature, work = _scale_feature(key, scaling)
                low, high = entry.get("scale_range", (0.5, 2.0))
                if not 0 < low <= 1 <= high or not math.isfinite(high):
                    raise ValueError("Scaling bounds must be finite and include ratio 1")
                self.scalable.append((feature, work, low, high, entry))
            if key in self.entries:
                raise ValueError(f"Duplicate operator cost: {key}")
            self.entries[key] = entry

    @classmethod
    def from_path(cls, path: Path, *, hardware):
        data = json.loads(Path(path).read_text())
        if data["hardware"] != hardware:
            raise ValueError(f"Cost table hardware {data['hardware']!r} differs from {hardware!r}")
        return cls(hardware, data["entries"], software=data.get("software", ""))

    def lookup(self, key):
        if key in self.entries:
            entry = self.entries[key]
            return {"duration_ns": entry["duration_ns"], "source": entry["source"], "scaled": False}
        candidates, anchors = [], []
        for feature, work, low, high, entry in self.scalable:
            if key[:2] != (entry["kernel"], entry["dtype"]):
                continue
            target_feature, target_work = _scale_feature(key, entry["scaling"])
            ratio = target_work / work
            if target_feature == feature:
                anchors.append((work, entry))
                if low <= ratio <= high:
                    candidates.append((abs(math.log(ratio)), entry, ratio))
        if anchors:
            lower = max((a for a in anchors if a[0] < target_work), default=None, key=lambda a: a[0])
            upper = min((a for a in anchors if a[0] > target_work), default=None, key=lambda a: a[0])
            equivalent = any(a[0] == target_work for a in anchors)
            if lower and upper and not equivalent:
                fraction = (target_work - lower[0]) / (upper[0] - lower[0])
                duration = lower[1]["duration_ns"] + fraction * (upper[1]["duration_ns"] - lower[1]["duration_ns"])
                return {"duration_ns": max(1, round(duration)), "scaled": True, "interpolated": True,
                        "source": f"interpolation: {lower[1]['source']}; {upper[1]['source']}"}
        if not candidates:
            raise KeyError(key)
        _, entry, ratio = min(candidates, key=lambda candidate: candidate[0])
        return {"duration_ns": max(1, round(entry["duration_ns"] * ratio)),
                "source": entry["source"], "scaled": True, "work_ratio": ratio}

    def __getitem__(self, key):
        return self.lookup(key)["duration_ns"]

    def coverage(self, tasks, *, extra_keys=()):
        keys = dict.fromkeys(task.cost_key for task in tasks if task.kind == "compute")
        keys.update(dict.fromkeys(extra_keys))
        covered, missing = [], []
        for key in keys:
            row = dict(kernel=key[0], dtype=key[1], shape=key[2], sequence_lengths=key[3])
            try:
                covered.append(row | self.lookup(key))
            except KeyError:
                missing.append(row)
        return {"hardware": self.hardware, "covered": covered, "missing": missing}

    def write(self, path):
        Path(path).write_text(json.dumps({"hardware": self.hardware, "software": self.software,
                                         "entries": list(self.entries.values())}, indent=2) + "\n")

    @classmethod
    def from_aiob(cls, path, *, hardware, bindings, software=""):
        """Import compatible AIOB sections with caller-supplied shape metadata.

        AIOB's processed time_gpu_avg values are microseconds. Its example has
        no reliable GPU/shape metadata, and fused sections cannot be split into
        unrelated operators automatically.
        """
        sections, current = {}, None
        for line in Path(path).read_text().splitlines():
            header = re.fullmatch(r"(\w+):", line)
            if header:
                current = header.group(1)
            average = re.fullmatch(r"\s+time_gpu_avg:\s+([\d.eE+-]+)\s*", line)
            if average and current:
                sections[current] = float(average.group(1))
        entries = []
        for binding in bindings:
            entry = dict(binding)
            section = entry.pop("section")
            value = sections[section]
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"Invalid AIOB average in {section}")
            entries.append(entry | {"duration_ns": max(1, round(value * 1000)),
                                    "source": f"{Path(path)}#{section}"})
        return cls(hardware, entries, software=software)


def _fit_fixed_cost(anchors):
    """Fit T=t0+rho*R with a nonnegative fixed cost, from multiple work sizes.

    A single measurement cannot identify the fixed and throughput terms. This
    fit only uses baseline device times, never target measurements or role walls.
    """
    xs = [row["roofline_ns"] for row in anchors]
    ys = [row["entry"]["duration_ns"] for row in anchors]
    if len(set(xs)) < 2:
        raise KeyError("At least two distinct baseline work sizes are needed to separate fixed cost")
    xmean, ymean = sum(xs) / len(xs), sum(ys) / len(ys)
    variance = sum((x - xmean) ** 2 for x in xs)
    slope = sum((x - xmean) * (y - ymean) for x, y in zip(xs, ys)) / variance
    if slope <= 0:
        raise KeyError("Baseline timings do not identify a positive throughput term")
    fixed = max(0.0, min(min(ys), ymean - slope * xmean))
    slope = sum(x * (y - fixed) for x, y in zip(xs, ys)) / sum(x * x for x in xs)
    residual = math.sqrt(sum((y - fixed - slope * x) ** 2 for x, y in zip(xs, ys)) / len(xs))
    return fixed, residual


def _fit_per_call_cost(anchors):
    """Separate repeated device-kernel cost from work using the measured N/P grid."""
    calls = [row["key"][2][1] for row in anchors]
    roofs = [row["roofline_ns"] for row in anchors]
    times = [row["entry"]["duration_ns"] for row in anchors]
    pp, rr = sum(p * p for p in calls), sum(r * r for r in roofs)
    pr = sum(p * r for p, r in zip(calls, roofs))
    pt = sum(p * t for p, t in zip(calls, times))
    rt = sum(r * t for r, t in zip(roofs, times))
    determinant = pp * rr - pr * pr
    if determinant <= 1e-12 * pp * rr:
        raise KeyError("Device-call and data-work terms need independently varied N/P measurements")
    per_call = (pt * rr - rt * pr) / determinant
    rho = (rt * pp - pt * pr) / determinant
    if per_call <= 0 or rho <= 0:
        raise KeyError("N/P grid does not identify positive device-call and throughput terms")
    residual = math.sqrt(sum((t - per_call * p - rho * r) ** 2
                             for p, r, t in zip(calls, roofs, times)) / len(times))
    return {"per_call_ns": per_call, "rho": rho, "rmse_ns": residual}


class PortableOperatorCosts:
    """Scale one baseline implementation by actual work and target GPU rates.

    Families are exact kernel/dtype/compute-path matches. A separately supplied
    work estimator lets serving modules share this calculation without treating
    their fused implementations as training kernels. Unknown or single-size
    families remain uncovered; the historical table is never a silent fallback.
    """
    def __init__(self, table, *, baseline_hardware, target_hardware,
                 work_estimator=operator_work):
        self.baseline_hardware = baseline_hardware
        self.target_hardware = target_hardware
        self.hardware, self.software = target_hardware.name, table.software
        self.work_estimator = work_estimator
        if table.hardware != baseline_hardware.name:
            raise ValueError("Baseline table and baseline hardware differ")
        self.entries = table.entries
        self.families = {}
        for key, entry in self.entries.items():
            try:
                work = work_estimator(key)
                ideal = baseline_hardware.roofline_ns(work.flops, work.memory_bytes, work.compute_path)
            except KeyError:
                continue
            # Legacy flat-count rows cannot identify the tensor-count effects
            # in newer multi-tensor descriptors, even with the same kernel name.
            family = key[:2] + (work.compute_path, len(work.features))
            self.families.setdefault(family, []).append({
                "key": key, "entry": entry, "work": work, "roofline_ns": ideal,
            })
        self.fits = {}
        for family, anchors in self.families.items():
            try:
                if family[0] in ("gpu_cast_fp32_bf16", "gradient_accumulate") and family[3] == 2:
                    self.fits[family] = _fit_per_call_cost(anchors)
                else:
                    self.fits[family] = _fit_fixed_cost(anchors)
            except KeyError as error:
                self.fits[family] = str(error)

    @classmethod
    def from_path(cls, path, *, baseline_hardware, target_hardware, work_estimator=operator_work):
        if not isinstance(baseline_hardware, GPUHardware):
            baseline_hardware = GPUHardware.from_path(baseline_hardware)
        if not isinstance(target_hardware, GPUHardware):
            target_hardware = GPUHardware.from_path(target_hardware)
        table = OperatorCostTable.from_path(path, hardware=baseline_hardware.name)
        return cls(table, baseline_hardware=baseline_hardware, target_hardware=target_hardware,
                   work_estimator=work_estimator)

    def lookup(self, key):
        work = self.work_estimator(key)
        target_ideal = self.target_hardware.roofline_ns(work.flops, work.memory_bytes, work.compute_path)
        family = key[:2] + (work.compute_path, len(work.features))
        anchors = self.families.get(family, [])
        if not anchors:
            raise KeyError(f"No baseline implementation family: {family}")
        # The known baseline point remains a useful regression without claiming
        # that the same duration applies on another GPU.
        if self.baseline_hardware == self.target_hardware and key in self.entries:
            entry = self.entries[key]
            return {"duration_ns": entry["duration_ns"], "source": entry["source"],
                    "kind": "measured", "scaled": False, "extrapolated": False,
                    "approximate": False, "unseparated_fixed": False,
                    "scaling_method": "baseline_measurement"}
        fit = self.fits[family]
        if isinstance(fit, str):
            raise KeyError(f"Unsupported portable cost for {family}: {fit}")
        extrapolated = any(target < min(a["work"].features[i] for a in anchors)
                           or target > max(a["work"].features[i] for a in anchors)
                           for i, target in enumerate(work.features))
        metadata = {"kind": "scaled", "scaled": True, "extrapolated": extrapolated,
                    "baseline_hardware": self.baseline_hardware.name, "target_hardware": self.target_hardware.name,
                    "compute_path": work.compute_path, "flops": work.flops, "memory_bytes": work.memory_bytes,
                    "roofline_ns": target_ideal}
        if isinstance(fit, dict):
            calls = key[2][1]
            fixed = calls * fit["per_call_ns"]
            return metadata | {"duration_ns": max(1, round(fixed + fit["rho"] * target_ideal)),
                               "source": "; ".join(dict.fromkeys(a["entry"]["source"] for a in anchors)),
                               "approximate": False, "unseparated_fixed": False,
                               "scaling_method": "per_call_plus_roofline", "device_calls": calls,
                               "per_call_ns": fit["per_call_ns"], "fixed_ns": fixed, "rho": fit["rho"],
                               "baseline_fit_rmse_ns": fit["rmse_ns"],
                               "assumption": "per-call device fixed cost and data efficiency transfer; excludes CPU service"}
        fixed, residual = fit
        def distance(anchor):
            return sum(math.log(target / base) ** 2
                       for target, base in zip(work.features, anchor["work"].features))

        exact = next((anchor for anchor in anchors if anchor["key"] == key), None)
        nearest = [exact] if exact is not None else sorted(anchors, key=distance)[:2]
        distances = [distance(anchor) for anchor in nearest]
        if distances[0] == 0:
            # A known layout uses its own measurement. For an unseen layout,
            # equal features represent an approximation; average those anchors
            # rather than making CSV insertion order decide its cost.
            nearest = [exact] if exact is not None else [a for a in anchors if distance(a) == 0]
            weights = [1.0] * len(nearest)
        else:
            weights = [1 / d for d in distances]
        if any(anchor["entry"]["duration_ns"] <= fixed for anchor in nearest):
            # User-approved coarse treatment of short fixed-dominated points:
            # scale the observed whole DEVICE time, explicitly without claiming
            # that its fixed and hardware-dependent terms were separated.
            ratio = sum(weight * anchor["entry"]["duration_ns"] / anchor["roofline_ns"]
                        for anchor, weight in zip(nearest, weights)) / sum(weights)
            return metadata | {"duration_ns": max(1, round(ratio * target_ideal)),
                               "source": "; ".join(a["entry"]["source"] for a in nearest),
                               "approximate": True, "unseparated_fixed": True,
                               "scaling_method": "unseparated_roofline_ratio",
                               "baseline_fit_rmse_ns": residual,
                               "assumption": "whole measured device time scales with roofline ratio; fixed cost unresolved"}
        rho = sum(weight * (anchor["entry"]["duration_ns"] - fixed) / anchor["roofline_ns"]
                  for anchor, weight in zip(nearest, weights)) / sum(weights)
        return metadata | {"duration_ns": max(1, round(fixed + rho * target_ideal)),
                "source": "; ".join(a["entry"]["source"] for a in nearest),
                "approximate": False, "unseparated_fixed": False,
                "scaling_method": "fixed_plus_roofline", "fixed_ns": fixed, "rho": rho,
                "baseline_fit_rmse_ns": residual,
                "assumption": "baseline implementation efficiency and fixed device cost transfer"}

    def __getitem__(self, key):
        return self.lookup(key)["duration_ns"]

    def coverage(self, tasks, *, extra_keys=()):
        keys = dict.fromkeys(task.cost_key for task in tasks if task.kind == "compute")
        keys.update(dict.fromkeys(extra_keys))
        covered, missing = [], []
        for key in keys:
            row = dict(kernel=key[0], dtype=key[1], shape=key[2], sequence_lengths=key[3])
            try:
                covered.append(row | self.lookup(key))
            except KeyError as error:
                missing.append(row | {"kind": "unsupported", "reason": str(error)})
        return {"hardware": self.hardware, "baseline_hardware": self.baseline_hardware.name,
                "covered": covered, "missing": missing}
