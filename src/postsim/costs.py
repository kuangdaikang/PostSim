"""Measured operator costs, with explicit, bounded shape scaling."""
import json
import heapq
import math
from collections import Counter
from pathlib import Path
import re

from .hardware import GPUHardware
from .operator_work import operator_cost_reference, operator_work


class _CostKeyCollector:
    """Reuse operator expansion without creating tasks, dependencies or states."""
    def __init__(self):
        self.keys = {}
        self.rank, self.prefix = 0, ""
        self.compute_tail = self.communication_tail = self.reduce_scatter_tail = None
        self.compute_tails = {}

    def compute(self, name, kernel, shape, *context, dtype="bf16", lengths=(), control=False, **unused):
        if not control:
            self.keys.setdefault((kernel, dtype, tuple(shape), tuple(lengths)), None)

    def collective(self, *args, **kwargs):
        return None

    def transfer(self, *args, **kwargs):
        return None

    def host(self, *args, **kwargs):
        return None

    def interval(self, *args):
        pass


def _cost_batch_signature(batch):
    """Sample identities do not affect work; their count can affect value loss."""
    def freeze(value):
        if isinstance(value, dict):
            return tuple((key, freeze(item)) for key, item in sorted(value.items()))
        if isinstance(value, (list, tuple)):
            return tuple(map(freeze, value))
        return value
    return tuple((key, len(value) if key == "sample_ids" else freeze(value))
                 for key, value in sorted(batch.items()))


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
            empty_segments = key[0] in ("moe_chunk_sort", "vllm_moe_gemm_up", "vllm_moe_gemm_down")
            if (not hardware or not key[0] or key[1] not in ("bf16", "fp32", "int64", "uint8")
                    or not key[2] or any(type(n) is not int or n < 1 for n in key[2])
                    or any(type(n) is not int or n < (0 if empty_segments else 1) for n in key[3])):
                raise ValueError("Costs need positive dimensions; only MoE segment counts may contain zeros")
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
        return self.coverage_keys((task.cost_key for task in tasks if task.kind == "compute"), extra_keys=extra_keys)

    def coverage_keys(self, keys, *, extra_keys=()):
        keys = dict.fromkeys(keys)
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
    """Fit relative residuals of T=t0+rho*R across source work sizes.

    A single measurement cannot identify the fixed and throughput terms. This
    fit only uses baseline device times, never target measurements or role walls.
    """
    xs = [row["roofline_ns"] for row in anchors]
    ys = [row["entry"]["duration_ns"] for row in anchors]
    if len(set(xs)) < 2:
        raise KeyError("At least two distinct baseline work sizes are needed to separate fixed cost")
    # Equal relative-error weight prevents long kernels from erasing the
    # independently measured fixed-service plateau of short kernels.
    weights = [1 / (y * y) for y in ys]
    total = sum(weights)
    xmean = sum(w * x for w, x in zip(weights, xs)) / total
    ymean = sum(w * y for w, y in zip(weights, ys)) / total
    variance = sum(w * (x - xmean) ** 2 for w, x in zip(weights, xs))
    slope = sum(w * (x - xmean) * (y - ymean) for w, x, y in zip(weights, xs, ys)) / variance
    if slope <= 0:
        raise KeyError("Baseline timings do not identify a positive throughput term")
    fixed = max(0.0, min(min(ys), ymean - slope * xmean))
    slope = (sum(w * x * (y - fixed) for w, x, y in zip(weights, xs, ys))
             / sum(w * x * x for w, x in zip(weights, xs)))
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

    The shared rule is T=n*t0+rho*(source_efficiency/target_efficiency)
    *max(F/compute_rate, bytes/bandwidth).
    Most operator keys represent one launch; multi-call keys supply n.
    Source sweeps at matching layouts identify fixed service; the remaining
    measured service, rather than a family-wide fitted time, defines efficiency.
    Families retain kernel implementation identity. Supported precision changes
    reuse measured implementation/shape residuals with explicit hardware
    efficiencies, actual bytes and target rates. Sparse families use marked whole-device-time
    scaling when fixed cost cannot be identified. A separate work estimator
    keeps serving implementations distinct; unknown kernels stay uncovered.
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
        self.anchors_by_key = {}
        for key, entry in self.entries.items():
            try:
                work = work_estimator(key)
                ideal = baseline_hardware.roofline_ns(work.flops, work.memory_bytes, work.compute_path)
            except KeyError:
                continue
            # Legacy flat-count rows cannot identify the tensor-count effects
            # in newer multi-tensor descriptors, even with the same kernel name.
            family = key[:2] + (work.compute_path, len(work.features))
            anchor = {"key": key, "entry": entry, "work": work, "roofline_ns": ideal}
            self.families.setdefault(family, []).append(anchor)
            self.anchors_by_key[key] = anchor
        self.fits = {}
        structural = {}
        for family, anchors in self.families.items():
            for anchor in anchors:
                key = anchor["key"]
                structural.setdefault((family, key[2][1:], len(key[3])), []).append(anchor)
        # Separate fixed service within a measured layout, rather than fitting
        # one intercept across unrelated matrix widths, vocabularies or heads.
        # Only source measurements participate; absent size sweeps keep the
        # original family estimate.
        self.structural_fits = {}
        for layout, anchors in structural.items():
            try:
                self.structural_fits[layout] = _fit_fixed_cost(anchors)
            except KeyError:
                pass
        self.feature_bounds = {}
        for family, anchors in self.families.items():
            self.feature_bounds[family] = tuple((min(values), max(values))
                for values in zip(*(a["work"].features for a in anchors)))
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

    def _family(self, key, work):
        family = key[:2] + (work.compute_path, len(work.features))
        if family not in self.families:
            reference = operator_cost_reference(key)
            reference_work = self.work_estimator(reference)
            family = reference[:2] + (reference_work.compute_path, len(reference_work.features))
        return family

    def lookup(self, key):
        work = self.work_estimator(key)
        target_ideal = self.target_hardware.roofline_ns(work.flops, work.memory_bytes, work.compute_path)
        reference_ideal = self.baseline_hardware.roofline_ns(work.flops, work.memory_bytes, work.compute_path)
        efficiency_ratio = (self.baseline_hardware.execution_efficiency
                            / self.target_hardware.execution_efficiency)
        family = self._family(key, work)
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
        extrapolated = any(target < lower or target > upper
                           for target, (lower, upper) in zip(work.features, self.feature_bounds[family]))
        metadata = {"kind": "scaled", "scaled": True, "extrapolated": extrapolated,
                    "baseline_hardware": self.baseline_hardware.name, "target_hardware": self.target_hardware.name,
                    "compute_path": work.compute_path, "flops": work.flops, "memory_bytes": work.memory_bytes,
                    "roofline_ns": target_ideal,
                    "baseline_execution_efficiency": self.baseline_hardware.execution_efficiency,
                    "target_execution_efficiency": self.target_hardware.execution_efficiency,
                    "hardware_efficiency_ratio": efficiency_ratio}
        precision_scaled = family[1] != key[1]
        storage_scaled = key[0] in ("adamw", "init_optimizer_moments") and len(key[2]) in (4, 5)
        approximate = precision_scaled or storage_scaled
        if approximate:
            metadata.update(baseline_dtype=family[1], precision_scaled=precision_scaled, storage_scaled=storage_scaled,
                precision_assumption="Same implementation/shape residual with hardware efficiency ratio; actual arithmetic and storage")
        def distance(anchor):
            # Compare work on the same reference GPU. Shape proximity alone
            # can otherwise make empty-work anchors neighbors of active work.
            return (sum(math.log(target / base) ** 2
                        for target, base in zip(work.features, anchor["work"].features))
                    + math.log(reference_ideal / anchor["roofline_ns"]) ** 2)

        if isinstance(fit, str):
            anchor = min(anchors, key=distance)
            return metadata | {
                "duration_ns": max(1, round(anchor["entry"]["duration_ns"] * target_ideal
                                             / anchor["roofline_ns"] * efficiency_ratio)),
                "source": anchor["entry"]["source"], "approximate": True, "unseparated_fixed": True,
                "scaling_method": "unseparated_roofline_ratio", "unseparated_reason": fit,
                "assumption": "Whole device time scales by roofline and explicit hardware efficiency ratios; no fixed cost inferred",
            }
        exact = self.anchors_by_key.get(key)
        nearest = [exact] if exact is not None else heapq.nsmallest(2, anchors, key=distance)
        distances = [distance(anchor) for anchor in nearest]
        if distances[0] == 0:
            # A known layout uses its own measurement. For an unseen layout,
            # equal features represent an approximation; average those anchors
            # rather than making CSV insertion order decide its cost.
            nearest = [exact] if exact is not None else [a for a in anchors if distance(a) == 0]
            weights = [1.0] * len(nearest)
        else:
            weights = [1 / d for d in distances]
        fixed = rho = residual = 0.0
        multi_call = isinstance(fit, dict)
        structural_count = 0
        for anchor, weight in zip(nearest, weights):
            anchor_key = anchor["key"]
            local = self.structural_fits.get((family, anchor_key[2][1:], len(anchor_key[3])))
            if local is not None:
                offset, rmse = local
                structural_count += 1
            elif multi_call:
                offset, rmse = anchor_key[2][1] * fit["per_call_ns"], fit["rmse_ns"]
            else:
                offset, rmse = fit
            # A fit must not assign more fixed work than its actual anchor.
            # The remaining measured service, not a global fitted efficiency,
            # is what migrates with target throughput.
            offset = min(offset, anchor["entry"]["duration_ns"])
            rho += weight * (anchor["entry"]["duration_ns"] - offset) / anchor["roofline_ns"]
            call_ratio = key[2][1] / anchor_key[2][1] if multi_call else 1
            fixed += weight * offset * call_ratio
            residual += weight * rmse
        total_weight = sum(weights)
        fixed, rho, residual = fixed / total_weight, rho / total_weight, residual / total_weight
        return metadata | {"duration_ns": max(1, round(fixed + rho * target_ideal * efficiency_ratio)),
                "source": "; ".join(a["entry"]["source"] for a in nearest),
                "approximate": approximate, "unseparated_fixed": False,
                "scaling_method": "per_call_plus_roofline" if multi_call else "fixed_plus_roofline",
                "fixed_ns": fixed, "rho": rho,
                "fixed_fit_scope": "measured_layout" if structural_count == len(nearest) else "family_fallback",
                **({"device_calls": key[2][1], "per_call_ns": fixed / key[2][1]} if multi_call else {}),
                "baseline_fit_rmse_ns": residual,
                "assumption": "Source implementation/shape residual uses explicit hardware efficiency ratio; fixed device cost transfers"}

    def __getitem__(self, key):
        return self.lookup(key)["duration_ns"]

    def coverage(self, tasks, *, extra_keys=()):
        return self.coverage_keys((task.cost_key for task in tasks if task.kind == "compute"), extra_keys=extra_keys)

    def coverage_keys(self, keys, *, extra_keys=()):
        keys = dict.fromkeys(keys)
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


def validate_estimate_rates(rates):
    if (any(not math.isfinite(rates[key]) or not 0 < rates[key] <= 1
            for key in ("compute_efficiency", "memory_efficiency"))
            or not math.isfinite(rates["device_launch_ns"]) or rates["device_launch_ns"] < 0):
        raise ValueError("Estimated efficiencies must be in (0,1] and device launch cost nonnegative")


class EstimatedOperatorCosts(PortableOperatorCosts):
    """An explicitly selected catalog may provide named, unmeasured families.

    Existing measured families retain their normal lookup and failure behavior.
    Estimates never become measurement anchors or silently cover unknown work.
    """
    def __init__(self, *args, estimates, **kwargs):
        super().__init__(*args, **kwargs)
        self.estimates = estimates
        validate_estimate_rates(estimates["rates"])
        for rule in estimates["families"].values():
            validate_estimate_rates(estimates["rates"] | rule.get("rates", {}))
            if type(rule["device_launches"]) is not int or rule["device_launches"] < 1:
                raise ValueError("Estimated operator families need a positive device launch count")
        self.estimated_counts = Counter()
        self.software += "; explicitly enabled structural estimates: " + estimates["source"]

    def lookup(self, key):
        work = self.work_estimator(key)
        family = self._family(key, work)
        if family in self.families:
            return super().lookup(key)
        rule = self.estimates["families"].get(key[0])
        reference = operator_cost_reference(key)
        if rule is None or not ({key[1], reference[1]} & set(rule["dtypes"])):
            raise KeyError(f"No measured or explicitly estimated implementation family: {family}")
        rates = self.estimates["rates"] | rule.get("rates", {})
        compute = work.flops / (self.target_hardware.compute_rate(work.compute_path) * rates["compute_efficiency"]) * 1e9
        memory = work.memory_bytes / (self.target_hardware.memory_bandwidth_bytes_per_s * rates["memory_efficiency"]) * 1e9
        efficiency_ratio = (self.baseline_hardware.execution_efficiency
                            / self.target_hardware.execution_efficiency)
        duration = round(max(compute, memory) * efficiency_ratio
                         + rule["device_launches"] * rates["device_launch_ns"])
        self.estimated_counts[key[0]] += 1
        return {"duration_ns": max(1, duration), "kind": "estimated", "source": self.estimates["source"],
                "scaled": True, "extrapolated": True, "approximate": True, "unseparated_fixed": False,
                "scaling_method": "explicit_structural_roofline", "flops": work.flops,
                "memory_bytes": work.memory_bytes, "compute_path": work.compute_path,
                "baseline_execution_efficiency": self.baseline_hardware.execution_efficiency,
                "target_execution_efficiency": self.target_hardware.execution_efficiency,
                "hardware_efficiency_ratio": efficiency_ratio,
                "precision_scaled": key[1] not in rule["dtypes"],
                "estimate_parameters": rates | {"device_launches": rule["device_launches"]},
                "assumption": "Engineering efficiency and launch estimates; not measured or accuracy validated"}
