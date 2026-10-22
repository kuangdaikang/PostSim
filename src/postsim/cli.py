import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

from .backends.astra import NativeAstraBackend
from .backends.simai import AICBWorkloadSource, SimAIAnalytical, SimAISimulation, TrainingShape
from .errors import PostSimError
from .models import FixtureRoleModels
from .workload import Workload
from .runner import Simulator


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="PostSim: workflow, serving integration and native training references")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="Run synchronous GRPO models or explicitly declared control fixtures")
    run.add_argument("--config", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True, help="New directory; prior evidence is never overwritten")
    inspect = sub.add_parser("training-source", help="Generate and inspect AICB CPU workload; not full training execution")
    inspect.add_argument("--repository", type=Path, required=True)
    inspect.add_argument("--sequence-length", type=int, required=True)
    inspect.add_argument("--output", type=Path, required=True)
    native_training = sub.add_parser("simai-training", help="Run the complete native SimAI-Analytical training reference")
    native_training.add_argument("--repository", type=Path, required=True)
    native_training.add_argument("--binary", type=Path, required=True)
    native_training.add_argument("--workload", type=Path, required=True, help="Complete native training workload text")
    native_training.add_argument("--output", type=Path, required=True)
    native_training.add_argument("--ranks", type=int, required=True, help="Virtual GPU count; no GPUs are used")
    native_training.add_argument("--gpus-per-server", type=int, required=True)
    native_training.add_argument("--nvlink-bw", type=float, required=True, help="Native SimAI -nv value")
    native_training.add_argument("--nic-bw", type=float, required=True, help="Native SimAI -nic value")
    native_training.add_argument("--nics-per-server", type=int, required=True)
    native_training.add_argument("--gpu-type", required=True, help="GPU type recognized by native SimAI")
    native_simulation = sub.add_parser("simai-simulation", help="Run native SimCCL/ns-3 training without reducing its graph")
    native_simulation.add_argument("--binary", type=Path, required=True)
    native_simulation.add_argument("--workload", type=Path, required=True)
    native_simulation.add_argument("--topology", type=Path, required=True)
    native_simulation.add_argument("--network-config", type=Path, required=True)
    native_simulation.add_argument("--output", type=Path, required=True)
    fsdp = sub.add_parser("fsdp2-source", help="Inspect verl CPU batches, dense-model operators and FSDP2 communication")
    fsdp.add_argument("--repository", type=Path, required=True)
    fsdp.add_argument("--python", type=Path, required=True, help="Interpreter of the existing verl environment")
    fsdp.add_argument("--runtime-config", type=Path, required=True, help="Resolved verl configuration")
    fsdp.add_argument("--model", type=Path, required=True, help="Local supported Qwen3/Llama configuration; weights are not loaded")
    fsdp.add_argument("--workload", type=Path, required=True)
    fsdp.add_argument("--ranks", type=int, required=True, help="Virtual DP ranks; no GPUs are used")
    fsdp.add_argument("--output", type=Path, required=True)
    costs = sub.add_parser("operator-costs", help="Check training, policy-forward and publication cost coverage")
    costs.add_argument("--source", type=Path, required=True, help="fsdp2-source workload.json")
    costs.add_argument("--table", type=Path, required=True)
    costs.add_argument("--hardware", required=True, help="Exact hardware label expected in the table")
    costs.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "operator-costs":
            from .costs import OperatorCostTable
            from .training import FSDP2OperatorWorkload
            from .publication import publication_cost_keys
            work = FSDP2OperatorWorkload(json.loads(args.source.read_text()))
            tasks = [task for i in range(len(work.source["steps"])) for task in work.tasks(i)]
            for forward in work.source.get("forwards", []):
                tasks.extend(work.forward_tasks(forward["round_id"], forward["role"]))
            table = OperatorCostTable.from_path(args.table, hardware=args.hardware)
            coverage = table.coverage(tasks, extra_keys=publication_cost_keys(work.source))
            args.output.mkdir(parents=True, exist_ok=False)
            (args.output / "coverage.json").write_text(json.dumps(coverage, indent=2) + "\n")
            print(json.dumps({"hardware": table.hardware, "covered": len(coverage["covered"]),
                              "missing": len(coverage["missing"])}, indent=2))
            return 0 if not coverage["missing"] else 2
        if args.command == "simai-simulation":
            result = SimAISimulation(args.binary).run(args.workload, args.topology, args.network_config, args.output)
            print(json.dumps({key: result[key] for key in ("mode", "native_completion_ns", "rank0_streams_injected",
                                                           "rank0_streams_finished", "shared_clock_connected")}, indent=2))
            return 0
        if args.command == "simai-training":
            result = SimAIAnalytical(args.repository, args.binary).run(
                args.workload, args.output, ranks=args.ranks, gpus_per_server=args.gpus_per_server,
                nvlink_bw=args.nvlink_bw, nic_bw=args.nic_bw, nics_per_server=args.nics_per_server,
                gpu_type=args.gpu_type)
            print(json.dumps({k: result[k] for k in ("mode", "scope", "virtual_ranks", "reported_layer_rows",
                                                    "reported_total_us", "shared_clock_connected")}, indent=2))
            return 0
        if args.command == "fsdp2-source":
            from .backends.fsdp2 import VerlFSDP2Source
            from .training import FSDP2OperatorWorkload
            result = VerlFSDP2Source(args.repository, args.python).generate(
                Workload.from_path(args.workload), args.runtime_config, args.model, args.ranks, args.output.resolve())
            operator_work = FSDP2OperatorWorkload(result)
            steps = [{"step": index, "tasks": [asdict(task) for task in operator_work.tasks(index)]}
                     for index in range(len(result["steps"]))]
            forwards = [{"round_id": forward["round_id"], "role": forward["role"],
                         "tasks": [asdict(task) for task in operator_work.forward_tasks(forward["round_id"], forward["role"])]}
                        for forward in result["forwards"]]
            (args.output / "operators.json").write_text(json.dumps({"training": steps, "forwards": forwards}, indent=2) + "\n")
            print(json.dumps({"scope": result["scope"], "ranks": result["ranks"], "steps": len(steps),
                              "fsdp_units": len(result["model"]["units"]),
                              "tasks": sum(len(step["tasks"]) for step in (*steps, *forwards))}, ensure_ascii=False, indent=2))
            return 0
        if args.command == "training-source":
            result = AICBWorkloadSource(args.repository).generate_fixture(
                TrainingShape(args.sequence_length), args.output.resolve())
            print(json.dumps({"scope": result["scope"], "rows": len(result["rows"]),
                              "source_path": result["source_path"]}, ensure_ascii=False, indent=2))
            return 0
        config_path = args.config.resolve()
        config = json.loads(config_path.read_text())
        if config["role_models"]["kind"] == "fsdp2":
            from .grpo import run_sync_grpo
            output = args.output.resolve()
            output.mkdir(parents=True, exist_ok=False)
            summary = run_sync_grpo(config, config_path.parent, output)
            print(json.dumps({k: summary[k] for k in ("status", "scope", "total_ns", "completed_rounds", "diagnosis")},
                             ensure_ascii=False, indent=2))
            return 0 if summary["status"] == "completed" else 2
        if config["role_models"]["kind"] != "synthetic_fixture":
            raise ValueError("First workflow driver requires explicitly declared synthetic fixture models")
        workload = Workload.from_path((config_path.parent / config["workload"]).resolve())
        models = FixtureRoleModels(config["role_models"])
        output = args.output.resolve()
        output.mkdir(parents=True, exist_ok=False)
        repository = (config_path.parent / config["backend"]["repository"]).resolve()
        generation = None
        if "generation" in config:
            if config["generation"]["kind"] != "llmservingsim_profile_fixture":
                raise ValueError("Unsupported generation executor")
            from .backends.llmservingsim import LLMServingSimGeneration
            generation = LLMServingSimGeneration(repository, config["generation"], output / "generation")
        backend = NativeAstraBackend(repository, output / "backend", configs=generation.configs if generation else None)
        if generation is not None:
            generation.backend = backend
        try:
            simulator = Simulator(config, backend, workload, models, generation)
        except Exception:
            backend.close()
            raise
        (output / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n")
        summary = simulator.run(output)
        print(json.dumps({k: summary[k] for k in ("framework", "status", "scope", "total_ns", "completed_rounds", "diagnosis")},
                         ensure_ascii=False, indent=2))
        return 0 if summary["status"] == "completed" else 2
    except (PostSimError, OSError, ValueError, KeyError) as exc:
        print(f"PostSim: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
