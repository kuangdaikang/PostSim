"""Compose the selected synchronous GRPO models and mature execution backends."""
import json

from .backends.astra import NativeAstraBackend
from .backends.llmservingsim import LLMServingSimGeneration
from .backends.simai import SimAISimulation
from .backends.simai_dag import SimAIDagBackend
from .backends.synchronous import SynchronousBackends
from .costs import PortableOperatorCosts
from .errors import CoverageMissing
from .hardware import GPUHardware
from .models import RoleModels
from .policy import FSDP2ForwardModel, GRPOControllerRoles
from .publication import FSDP2PublicationModel, RolloutResidency, RolloutSleepModel, TransitionCosts, publication_cost_keys
from .runner import Simulator
from .serving_costs import ServingCosts
from .training import FSDP2OperatorWorkload, FSDP2TrainingModel
from .workload import Workload


# Same location shares a preset across hardware/models; different locations do not.
# Engineering approximations, not isolated service measurements or residual fits.
CPU_VMM_PRESETS_NS = {
    "preparation": {
        "parameter_prepare": 600_000,  # Historical pre-unshard CPU service ~0.52–0.78 ms/unit.
        "reference_copy_prepare": 800_000,  # Coarse amortization, ~120 ms / 156 unit calls.
        "gradient_pack_prepare": 1_000_000,  # Warm reduction preparation ~176–180 ms / 156 calls.
        "optimizer_state_prepare": 180_000_000,  # First-step driver wall excluding nested sqrt ~173–182 ms.
        "optimizer_workspace_prepare": 120_000_000,  # Short warm sqrt observations ~124–126 ms.
    },
    # Rounded runtime_cost_revision boundary observations in the calibration record.
    "management": {
        "sleep": 130_000_000,
        "actor_cache_release": 350_000_000,
        "wake_weights": 90_000_000,
        "wake_kv": 130_000_000,
    },
}


def run_sync_grpo(config, config_dir, output):
    def path(value):
        return (config_dir / value).resolve()
    model = config["role_models"]
    source = json.loads(path(model["source"]).read_text())
    portable = config["portable_costs"]
    if any(model.get(key) for key in ("transition_costs", "buffer_costs", "forward_host_costs")):
        raise ValueError("Portable GRPO cannot use hardware/model-specific transition, buffer or host timing tables")
    baseline = GPUHardware.from_path(path(portable["baseline_hardware"]))
    target = GPUHardware.from_path(path(portable["target_hardware"]))
    source["settings"].update(portable_costs=True, analytic_transfers=True)
    source["transfer_paths"] = portable["transfer_paths"]
    transfer_resources = portable["transfer_resources"]
    costs = PortableOperatorCosts.from_path(path(model["cost_table"]),
        baseline_hardware=baseline, target_hardware=target)
    provider = ServingCosts.from_profile(path(portable["serving_profile"]),
        model_config=path(portable["serving_model_config"]), tp=portable["serving_tp"],
        baseline_hardware=baseline, target_hardware=target, sampling=portable["sampling"],
        baseline_attention_implementation=portable["reference_attention_implementation"],
        attention_source=portable["reference_attention_source"],
        sampler_baseline=path(portable["sampler_baseline"]) if portable.get("sampler_baseline") else None)
    transitions = TransitionCosts(CPU_VMM_PRESETS_NS["management"],
        provenance="Per-location CPU/VMM presets shared across hardware/models; coarse approximation, not measured service")
    work = FSDP2OperatorWorkload(source)
    tasks = [t for i in range(len(source["steps"])) for t in work.tasks(i)]
    for forward in source["forwards"]:
        tasks.extend(work.forward_tasks(forward["round_id"], forward["role"]))
    coverage = costs.coverage(tasks, extra_keys=publication_cost_keys(source))
    (output / "cost_coverage.json").write_text(json.dumps(coverage, indent=2) + "\n")
    if coverage["missing"]:
        raise CoverageMissing(f"{len(coverage['missing'])} costs missing; see {output / 'cost_coverage.json'}")
    settings = dict(config["generation"])
    for key in ("cluster_config", "profile_root", "model_config_root"):
        if key in settings:
            settings[key] = str(path(settings[key]))
    settings["managed_residency"] = True
    generation = LLMServingSimGeneration(path(config["backend"]["repository"]), settings, output / "generation",
                                        cost_provider=provider)
    if len(generation.ranks) != source["ranks"]:
        raise ValueError("The selected colocated GRPO path requires equal FSDP and serving TP groups")
    provenance = f"{costs.hardware}; {path(model['cost_table'])}; {costs.software}"
    preparation = CPU_VMM_PRESETS_NS["preparation"]
    actor = FSDP2TrainingModel(work, costs, provenance, preparation_delays_ns=preparation)
    old = FSDP2ForwardModel(work, costs, provenance, role="old_log_prob", preparation_delays_ns=preparation)
    reference = FSDP2ForwardModel(work, costs, provenance, role="reference", preparation_delays_ns=preparation)
    residency = RolloutResidency(generation.ranks, generation.scheduler.memory.weight, generation.kv_pool_bytes)
    publication = FSDP2PublicationModel(source, costs, provenance, residency=residency, transition_costs=transitions)
    native = config["training_backend"]
    training = SimAIDagBackend(SimAISimulation(path(native["binary"]), timeout_s=native.get("timeout_s", 60)),
        path(native["topology"]), path(native["network_config"]), output / "training",
        transfer_resources=transfer_resources)
    backend = SynchronousBackends(NativeAstraBackend(generation.repository, output / "backend",
        ranks=len(generation.ranks), configs=generation.configs), training_backend=training)
    generation.backend = backend
    models = RoleModels({"sleep": RolloutSleepModel(residency, transitions), "old_log_prob": old,
                        "reference": reference, "update": actor, "publish": publication})
    controller = GRPOControllerRoles(backend)
    runtime = dict(config)
    runtime["limitations"] = [*config["limitations"],
        f"Portable GPU costs scale {baseline.name} reference implementations; cross-hardware/model accuracy is not validated",
        "Generation uses the configured reference attention implementation; target kernel/library equivalence and executability are not asserted",
        "CPU/VMM uses transaction-local presets shared across hardware/models; accuracy is unvalidated",
        "Rank-local host submission order and known scalar waits are retained; ordinary submission cost, allocator internals and within-operator preparation overlap are omitted; storage admission remains at GPU use"]
    runtime["cpu_vmm_preset"] = {"duration_ns": CPU_VMM_PRESETS_NS,
        "source": "Per-transaction engineering estimates from historical control/boundary/driver observations; not isolated service or validated accuracy"}
    runtime["transition_costs"] = {"duration_ns": transitions.durations, "source": transitions.provenance}
    runtime["workflow"] = {"policy_forwards": True, "reference": True, "rollout_sleep": True}
    runtime["storage"] = {"capacities": {"cpu:0": config["cpu_capacity_bytes"], **{
        f"gpu:{rank}": int(generation.scheduler.memory.npu_mem) for rank in generation.ranks}},
        "allocations": [*actor.layout.parameter_allocations(), *reference.parameter_allocations(),
                        *residency.initial_allocations()]}
    try:
        simulator = Simulator(runtime, backend, Workload.from_path(path(config["workload"])), models,
                              generation, role_executors={"score": controller, "advantage": controller})
    except Exception:
        backend.close()
        raise
    (output / "config.json").write_text(json.dumps(runtime, indent=2, ensure_ascii=False) + "\n")
    return simulator.run(output)
