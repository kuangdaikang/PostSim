import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

from .backends.simai import SimAISimulation
from .errors import PostSimError
from .workload import Workload


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="PostSim: workflow, serving integration and native training references")
    sub = parser.add_subparsers(dest="command", required=True)
    report = sub.add_parser("report", help="Summarize existing simulation metrics without running a backend")
    report.add_argument("--simulation", type=Path, required=True, help="Existing simulation output directory")
    run = sub.add_parser("run", help="Run synchronous GRPO/PPO on the native execution backends")
    run.add_argument("--hardware", type=Path, required=True, help="Complete target machine JSON")
    run.add_argument("--model", type=Path, required=True, help="Model, execution settings and workload JSON")
    root = Path(__file__).resolve().parents[2]
    run.add_argument("--serving-repository", type=Path, default=root / "related_work_code/llmservingsim")
    run.add_argument("--simai-binary", type=Path,
                     default=root.parent / ".artifacts/builds/simai_ns3/bin/scratch/ns3.36.1-AstraSimNetwork-default")
    run.add_argument("--cost-database", type=Path, default=root / "profiles/cost_database.json")
    run.add_argument("--verl-repository", type=Path, default=root / "related_work_code/verl")
    run.add_argument("--verl-python", type=Path,
                     help="CPU preparation interpreter; defaults to the local FSDP2 or Megatron environment")
    run.add_argument("--output", type=Path, required=True, help="New directory; prior evidence is never overwritten")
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
        if args.command == "report":
            from .report import write_report
            result = write_report(args.simulation)
            print(json.dumps({"report": str(args.simulation / "report.json"),
                              "status": result["simulation"]["status"]}, ensure_ascii=False, indent=2))
            return 0
        if args.command == "operator-costs":
            from .costs import OperatorCostTable
            from .training import FSDP2OperatorWorkload
            from .publication import publication_cost_keys
            source = json.loads(args.source.read_text())
            sources = [source, source["critic"]] if "critic" in source else [source]
            tasks = []
            for component in sources:
                work = FSDP2OperatorWorkload(component)
                tasks.extend(task for i in range(len(work.source["steps"])) for task in work.tasks(i))
                for forward in work.source.get("forwards", []):
                    tasks.extend(work.forward_tasks(forward["round_id"], forward["role"]))
            table = OperatorCostTable.from_path(args.table, hardware=args.hardware)
            coverage = table.coverage(tasks, extra_keys=publication_cost_keys(source))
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
        from .sync_rl import run_sync_rl
        from .configuration import prepare_task
        output = args.output.resolve()
        output.mkdir(parents=True, exist_ok=False)
        hardware = json.loads(args.hardware.read_text())
        task = prepare_task(args.model, hardware["gpu_count"], output,
                            verl_repository=args.verl_repository, verl_python=args.verl_python)
        summary = run_sync_rl(hardware, task, output,
            serving_repository=args.serving_repository.resolve(), simai_binary=args.simai_binary.resolve(),
            cost_database=args.cost_database.resolve())
        print(json.dumps({k: summary[k] for k in ("status", "scope", "total_ns", "completed_rounds", "diagnosis")},
                         ensure_ascii=False, indent=2))
        return 0 if summary["status"] == "completed" else 2
    except (PostSimError, OSError, ValueError, KeyError) as exc:
        print(f"PostSim: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
