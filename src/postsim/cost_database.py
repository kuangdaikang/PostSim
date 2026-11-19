"""One cost catalog for measured kernels and transaction-local control presets.

The catalog also locates transfer/communication observations and independent
holdouts. These are evidence for their own models, never additive kernel costs.
"""
from functools import lru_cache
import json
from pathlib import Path

from .costs import EstimatedOperatorCosts, OperatorCostTable, PortableOperatorCosts
from .hardware import GPUHardware
from .operator_work import operator_work
from .serving_costs import ServingCosts, load_sampler_entries, load_serving_profile, serving_work
from .world_model import world_operator_work
from .vision import VISION_KERNELS, vision_operator_work


def database_work(key):
    if key[0] in VISION_KERNELS:
        return vision_operator_work(key)
    if key[0].startswith("torch/"):
        return world_operator_work(key)
    return serving_work(key) if key[0].startswith("vllm/") else operator_work(key)


def _merge_entries(entries, table):
    for key, entry in table.entries.items():
        previous = entries.get(key)
        if previous is not None:
            if previous["duration_ns"] != entry["duration_ns"]:
                raise ValueError(f"Conflicting operator measurements for {key}: "
                                 f"{previous['source']} vs {entry['source']}")
            if entry["source"] != previous["source"]:
                previous["source"] += "; " + entry["source"]
        else:
            entries[key] = dict(entry)


class CostDatabase:
    def __init__(self, table, *, baseline_hardware, target_hardware, serving_settings, control,
                 estimates=None, basis=None, communication_estimates=None, communication_source=None):
        self.table, self.baseline_hardware = table, baseline_hardware
        estimator = EstimatedOperatorCosts if estimates is not None else PortableOperatorCosts
        self.costs = estimator(table, baseline_hardware=baseline_hardware,
            target_hardware=target_hardware, work_estimator=database_work,
            **({"estimates": estimates} if estimates is not None else {}))
        self.costs.lookup = lru_cache(maxsize=None)(self.costs.lookup)
        self.serving_settings = serving_settings
        self.control_presets_ns = control["duration_ns"]
        self.control_source = control["source"]
        self.basis = basis or {}
        self.basis["hardware_execution_efficiency"] = {
            "baseline": baseline_hardware.execution_efficiency,
            "target": target_hardware.execution_efficiency,
            "definition": "One relative multiplier per GPU; reference normalized to 1, not utilization"}
        self.communication_estimates = communication_estimates
        self.communication_source = communication_source

    @classmethod
    def from_path(cls, path, *, target_hardware):
        path = Path(path)
        selected = json.loads(path.read_text())
        reference = (path.parent / selected["reference_database"]).resolve() if "reference_database" in selected else path
        config = json.loads(reference.read_text()) if reference != path else selected
        root = reference.parent
        estimates = (json.loads((path.parent / selected["operator_estimates"]).read_text())
                     if "operator_estimates" in selected else None)
        communication_source = ((path.parent / selected["communication_estimates"]).resolve()
                                if "communication_estimates" in selected else None)
        communication_estimates = json.loads(communication_source.read_text()) if communication_source else None
        operators = config["operators"]
        baseline = GPUHardware.from_path(root / config["baseline_hardware"])
        if not isinstance(target_hardware, GPUHardware):
            target_hardware = GPUHardware.from_path(target_hardware)
        entries, software = {}, []
        for source in operators["tables"]:
            table = OperatorCostTable.from_path(root / source, hardware=baseline.name)
            _merge_entries(entries, table)
            software.append(table.software)
        serving_settings = None
        for profile in operators["serving_profiles"]:
            table, settings = load_serving_profile(root / profile["path"],
                model_config=root / profile["model_config"], tp=profile["tp"],
                baseline_hardware=baseline,
                baseline_attention_implementation=operators["baseline_attention_implementation"],
                attention_source=operators["attention_source"], include_sampler=False)
            if serving_settings is not None and any(
                    settings[field] != serving_settings[field] for field in ("prefix", "baseline_sampling")):
                raise ValueError("Generation profiles must share the runtime and sampling implementation")
            serving_settings = settings
            _merge_entries(entries, table)
            software.append(table.software)
        if serving_settings is None:
            raise ValueError("The cost database requires a generation profile")
        sampler = load_sampler_entries(root / config["generation"]["sampler"],
            baseline_hardware=baseline, prefix=serving_settings["prefix"],
            sampling=serving_settings["baseline_sampling"])
        _merge_entries(entries, OperatorCostTable(baseline.name, sampler))
        table = OperatorCostTable(baseline.name, entries.values(), software="; ".join(dict.fromkeys(software)))
        serving_settings["source"] = f"unified cost database: {path}"
        control = json.loads((root / config["control"]["presets"]).read_text())
        return cls(table, baseline_hardware=baseline, target_hardware=target_hardware,
            serving_settings=serving_settings, control=control, estimates=estimates,
            communication_estimates=communication_estimates,
            communication_source=str(communication_source) if communication_source else None,
            basis={"reference_database": str(reference), "selected_database": str(path),
                   "estimated_families": list(estimates["families"]) if estimates else [],
                   "communication_estimates": str(communication_source) if communication_source else None,
                   "validation": selected.get("validation", "Measured operator reference; scope-specific validation still required")})

    def serving(self, *, sampling):
        return ServingCosts(self.costs, sampling=dict(sampling), **self.serving_settings,
            communication_profile=self.communication_estimates, communication_source=self.communication_source)
