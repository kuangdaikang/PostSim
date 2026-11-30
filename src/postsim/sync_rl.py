"""Compose normal verl synchronous GRPO/PPO on mature execution backends."""
import json

from .backends.astra import NativeAstraBackend
from .backends.llmservingsim import LLMServingSimInference
from .backends.simai import SimAISimulation
from .backends.simai_dag import SimAIDagBackend
from .backends.synchronous import SynchronousBackends
from .configuration import prepare_reward_inputs, prepare_sync_inputs, training_source
from .errors import CoverageMissing
from .hardware import GPUHardware
from .models import RoleModels
from .cost_database import CostDatabase
from .policy import FSDP2ForwardModel, SyncControllerRoles
from .publication import FSDP2PublicationModel, RolloutResidency, RolloutSleepModel, TransitionCosts, publication_cost_keys
from .runner import Simulator
from .training import FSDP2OperatorWorkload, FSDP2TrainingModel
from .workload import Workload
from .serving_vision import MediaInputs
from .reward import NeuralReward


def run_sync_rl(hardware, task, output, *, serving_repository, simai_binary, cost_database):
    source, settings = prepare_sync_inputs(hardware, task, output)
    target = GPUHardware.from_dict(hardware["gpu"])
    transfer_resources = hardware["transfer_resources"]
    database = CostDatabase.from_path(cost_database, target_hardware=target)
    costs = database.costs
    presets = database.control_presets_ns
    provider = database.serving(sampling=task["sampling"])
    transitions = TransitionCosts(presets["management"],
        provenance=database.control_source)
    algorithm = source["algorithm"]
    sources = {"actor": source}
    if algorithm == "ppo":
        sources["critic"] = training_source(task, "critic")
        sources["critic"]["transfer_paths"] = source["transfer_paths"]
    workloads, model_classes = {}, {}
    for component, prepared in sources.items():
        if prepared["engine"] == "fsdp2":
            work_class, train_class, forward_class = FSDP2OperatorWorkload, FSDP2TrainingModel, FSDP2ForwardModel
        elif prepared["engine"] == "megatron":
            from .megatron import MegatronOperatorWorkload, MegatronTrainingModel, MegatronForwardModel
            work_class, train_class, forward_class = MegatronOperatorWorkload, MegatronTrainingModel, MegatronForwardModel
        else:
            raise ValueError(f"Unsupported prepared training engine: {prepared['engine']}")
        workloads[component] = work_class(prepared)
        model_classes[component] = train_class, forward_class
    if source["engine"] == "fsdp2":
        publication_class, publication_keys = FSDP2PublicationModel, publication_cost_keys(source)
    else:
        from .megatron_publication import MegatronPublicationModel, megatron_publication_cost_keys
        publication_class, publication_keys = MegatronPublicationModel, megatron_publication_cost_keys(source)
    coverage = costs.coverage_keys((key for workload in workloads.values() for key in workload.cost_keys()),
                                   extra_keys=publication_keys)
    (output / "cost_coverage.json").write_text(json.dumps(coverage, indent=2) + "\n")
    if coverage["missing"]:
        raise CoverageMissing(f"{len(coverage['missing'])} costs missing; see {output / 'cost_coverage.json'}")
    generation = LLMServingSimInference(serving_repository, settings, output / "generation",
                                        cost_provider=provider, host_delays_ns=presets["generation"])
    if len(generation.ranks) != source["ranks"]:
        raise ValueError("The colocated synchronous RL path requires the training and serving pools to cover the same ranks")
    provenance = f"{costs.hardware}; {cost_database}; {costs.software}"
    preparation = presets["preparation"]
    role_io = presets["role_io"]
    actor_class, forward_class = model_classes["actor"]
    work = workloads["actor"]
    actor = actor_class(work, costs, provenance, preparation_delays_ns=preparation, role_io_delays_ns=role_io)
    old = forward_class(work, costs, provenance, role="old_log_prob", preparation_delays_ns=preparation,
                        role_io_delays_ns=role_io)
    reference = (forward_class(work, costs, provenance, role="reference", preparation_delays_ns=preparation,
                               role_io_delays_ns=role_io) if source["reference"] else None)
    critic = values = None
    if algorithm == "ppo":
        critic_class, value_class = model_classes["critic"]
        critic = critic_class(workloads["critic"], costs, provenance,
                              preparation_delays_ns=preparation, role_io_delays_ns=role_io)
        values = value_class(workloads["critic"], costs, provenance, role="values",
                             preparation_delays_ns=preparation, role_io_delays_ns=role_io)
    residency = RolloutResidency(generation.ranks, generation.weight_bytes_by_rank, generation.kv_pool_bytes_by_rank,
                                static_buffer_bytes=generation.static_buffer_bytes_by_rank)
    publication = publication_class(source, costs, provenance, residency=residency, transition_costs=transitions,
                                    operator_submit_ns=presets["management"]["publication_parameter_submit"])
    groups, strategies = {}, {}
    if 'planning' in task:
        groups['policy'] = tuple(range(source['ranks']))
        strategies['policy'] = 'dp'
    for prepared in sources.values():
        if prepared["engine"] == "megatron":
            for name, members in prepared["parallel"]["groups"].items():
                if name in groups:
                    raise ValueError(f"Duplicate component communication group: {name}")
                groups[name] = members
                strategies[name] = prepared["parallel"]["group_strategies"][name]
    # Large mixed collectives can execute without a storage notification for hours.
    # This is a host wall-clock guard, independent of simulated task costs.
    training = SimAIDagBackend(SimAISimulation(simai_binary, timeout_s=21600,
        environment=hardware["simai"]["environment"],
        network_backend=hardware["simai"].get("network_backend", "flowsim")),
        output / "physical_topology.txt", output / "network.conf", output / "training",
        transfer_resources=transfer_resources, groups=groups, group_strategies=strategies)
    backend = SynchronousBackends(NativeAstraBackend(generation.repository, output / "backend",
        ranks=len(generation.ranks), configs=generation.configs, groups=generation.communication_groups), training_backend=training)
    generation.backend = backend
    if generation.vision:
        generation.media_inputs = MediaInputs(generation, costs, hardware["transfer_paths"])
    reward = None
    reward_settings = prepare_reward_inputs(hardware, task, output)
    if reward_settings is not None:
        reward_inference = LLMServingSimInference(serving_repository, reward_settings, output / "reward",
            cost_provider=provider, host_delays_ns=presets["generation"])
        reward_inference.backend = backend
        if reward_inference.vision:
            reward_inference.media_inputs = MediaInputs(reward_inference, costs, hardware["transfer_paths"])
        reward_native = NativeAstraBackend(reward_inference.repository, output / "reward_backend",
            ranks=len(reward_inference.ranks), configs=reward_inference.configs)
        reward = NeuralReward(reward_inference, reward_native, backend, hardware["transfer_paths"], presets["management"])
    planning = None
    workload_input = Workload(task['workload']['rounds'], algorithm=algorithm)
    if 'planning' in task:
        from .planning import PlanningGeneration
        from .world_inference import WorldModelInference
        world = WorldModelInference(task['planning']['world_model'], repository=serving_repository,
            provider=database.serving(sampling=task['sampling']), output=output / 'world_model',
            submit_ns=presets['kernel_submit'])
        planning = PlanningGeneration(generation, workload_input, world, hardware,
            task['planning'], task['model_config']['vision_config'], presets['preparation']['operator_submit'])
        if reward is not None and reward.inference.media_inputs is not None:
            reward.inference.media_inputs.source_view = planning.media_source
    by_role = {"sleep": RolloutSleepModel(residency, transitions), "old_log_prob": old,
               "update": actor, "publish": publication}
    if reference is not None:
        by_role["reference"] = reference
    if critic is not None:
        by_role.update(values=values, update_critic=critic)
    models = RoleModels(by_role, default_communication_group='policy' if planning is not None else 'world')
    controller = SyncControllerRoles(backend, presets["advantage"], score_ns=presets["rule_score"], algorithm=algorithm,
        cpu_memory_bandwidth_bytes_per_s=hardware["cpu"]["memory_bandwidth_bytes_per_s"],
        submission_ns=presets["preparation"]["operator_submit"])
    runtime = {"scope": task["scope"], "hardware": hardware, "model": task,
               "cost_basis": database.basis,
               "environment": {"serving_repository": str(serving_repository), "simai_binary": str(simai_binary),
                               "cost_database": str(cost_database)}}
    runtime["limitations"] = [*hardware.get("limitations", []), *task.get("limitations", []),
        f"Portable GPU costs scale {database.baseline_hardware.name} reference implementations; cross-hardware/model accuracy is not validated",
        "Generation uses the configured reference attention implementation; target kernel/library equivalence and executability are not asserted",
        "CUDA Graph scheduling and padding are retained while GPU-active reference costs are shared; CPU graph submission uses a common preset, compilation/fusion differences remain uncalibrated",
        "CPU/VMM uses transaction-local presets shared across hardware/models; accuracy is unvalidated",
        "Initial visual inputs use an entry preparation barrier on their colocated/P routes; D-local recomputation restores inputs on the active serving clock with shared host links and a rank-local cast; independent instances remain runnable",
        "Rank-local host submissions, role input/output and publication management use coarse presets; allocator internals and within-operator preparation overlap remain omitted; storage admission remains at GPU use",
        "Publication counts parameter submissions, bucket metadata and leader RPCs; receiver CPU work is aggregated per bucket and its cross-rank future join is approximated at the existing final barrier",
        "Rule scoring and advantage bookkeeping use separate common presets; an enabled frozen reward model replaces rule scoring with native pooling inference and level-one weight copies; no numeric rewards are required"]
    if training.simulation.network_backend == "flowsim":
        runtime["limitations"].append(
            "Training FlowSim shares directed-link bandwidth dynamically; packet queues, PFC/ECN and retransmissions are omitted and accuracy is unvalidated")
    if generation.disaggregated:
        runtime["limitations"].append(
            "PD sends block-aligned request KV after prefill, including P's first output token in the supplied output length; "
            "D starts only after transfer completion. Native generation links omit dynamic flow contention; PD accuracy is not validated")
    runtime["cpu_vmm_preset"] = {"duration_ns": presets,
        "source": database.control_source}
    runtime["transition_costs"] = {"duration_ns": transitions.durations, "source": transitions.provenance}
    runtime["workflow"] = {"algorithm": algorithm, "reference": source["reference"], "rollout_sleep": True,
                           "critic_warmup": source["controller"]["critic_warmup"]}
    if critic is not None:
        runtime["workflow"]["critic_steps"] = workloads["critic"].source["steps"]
        runtime["limitations"].append("PPO GAE/returns uses a CPU recurrence and bandwidth estimate, not a measured whole-role delay")
    runtime["storage"] = {"capacities": {"cpu:0": hardware["cpu"]["memory_capacity_bytes"], **{
        f"gpu:{rank}": generation.capacity_bytes for rank in range(hardware['gpu_count'])}},
        "allocations": [*actor.layout.parameter_allocations(),
                        *(reference.parameter_allocations() if reference is not None else ()),
                        *(critic.layout.parameter_allocations() if critic is not None else ()),
                        *residency.initial_allocations(),
                        *(planning.initial_allocations() if planning is not None else []),
                        *(reward.initial_allocations() if reward is not None else [])]}
    try:
        try:
            simulator = Simulator(runtime, backend, workload_input, models,
                                  planning or generation,
                                  role_executors={"score": reward or controller, "advantage": controller},
                                  round_cleanup=planning.release_round if planning is not None else None)
        except Exception:
            backend.close()
            raise
        (output / "config.json").write_text(json.dumps(runtime, indent=2, ensure_ascii=False) + "\n")
        return simulator.run(output)
    finally:
        if reward is not None:
            reward.native_backend.close()
