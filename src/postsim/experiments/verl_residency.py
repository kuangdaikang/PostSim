"""Prepare/run one small, isolated real verl GRPO case; preparation is CPU-only."""
import argparse
import csv
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys


VERL_COMMIT = "1876b06d0a3e4e71e06230be10af14492ca8a75b"
EXPECTED_PACKAGES = {"torch": "2.11.0+cu130", "vllm": "0.24.0", "transformers": "5.9.0", "ray": "2.55.1",
                     "flash-attn": "2.8.3"}


def parse_gpus(value):
    indices = [int(x) for x in value.split(",")]
    if not 1 <= len(indices) <= 4 or len(set(indices)) != len(indices) or min(indices) < 0:
        raise ValueError("Specify 1–4 distinct physical GPU indices; using more than 4 needs discussion")
    return indices


def gpu_snapshot():
    def query(kind, fields):
        proc = subprocess.run(["nvidia-smi", f"--query-{kind}={fields}", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, check=True, timeout=10)
        return list(csv.reader(io.StringIO(proc.stdout), skipinitialspace=True))
    devices = {int(i): {"uuid": uuid, "memory_used_mib": int(memory), "pids": []}
               for i, uuid, memory in query("gpu", "index,uuid,memory.used")}
    by_uuid = {device["uuid"]: device for device in devices.values()}
    for uuid, pid in query("compute-apps", "gpu_uuid,pid"):
        by_uuid[uuid]["pids"].append(int(pid))
    return devices


def require_idle(indices, devices):
    for index in indices:
        if index not in devices:
            raise ValueError(f"Unknown physical GPU {index}")
        state = devices[index]
        if state["pids"] or state["memory_used_mib"] > 1024:
            raise ValueError(f"GPU {index} is occupied: {state}; no experiment started")


def build_overrides(config, config_path, output, indices, microbatch, captures, mode):
    base = config_path.parent
    overrides = list(config["overrides"])
    controlled = {
        "trainer.use_v1": "true", "trainer.v1.trainer_mode": "sync", "trainer.nnodes": "1",
        "trainer.n_gpus_per_node": str(len(indices)), "actor_rollout_ref.hybrid_engine": "true",
        "algorithm.adv_estimator": "grpo", "actor_rollout_ref.actor.strategy": "fsdp2",
        "actor_rollout_ref.actor.fsdp_config.strategy": "fsdp2",
        "actor_rollout_ref.ref.fsdp_config.strategy": "fsdp2", "actor_rollout_ref.rollout.name": "vllm",
        "actor_rollout_ref.rollout.mode": "async", "actor_rollout_ref.actor.use_kl_loss": "true",
        "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu": str(microbatch),
        "actor_rollout_ref.rollout.tensor_model_parallel_size": str(len(indices)),
        "actor_rollout_ref.rollout.cudagraph_capture_sizes": json.dumps(captures),
    }
    for item in overrides:
        key = item.split("=", 1)[0].lstrip("+")
        if key in controlled or key.startswith("ray_kwargs."):
            raise ValueError(f"The residency launcher owns this configuration key: {key}")
    for key, value in controlled.items():
        overrides.append(f"{key}={value}")
    for key, field in (("actor_rollout_ref.model.path", "model_path"), ("data.train_files", "train_file"),
                       ("data.val_files", "validation_file")):
        path = (base / config[field]).resolve()
        if not path.exists():
            raise FileNotFoundError(path)
        overrides.append(f"{key}={json.dumps(str(path))}")
    overrides.extend([
        f"ray_kwargs.ray_init.num_cpus={3 * len(indices) + 18}", f"++ray_kwargs.ray_init.num_gpus={len(indices)}",
        "++ray_kwargs.ray_init.address=local", "++ray_kwargs.ray_init.include_dashboard=false",
        "++ray_kwargs.ray_init.object_store_memory=1073741824",
        f"++ray_kwargs.ray_init._temp_dir={json.dumps('/tmp/postsim-ray-' + hashlib.sha256(str(output).encode()).hexdigest()[:12])}",
        f"trainer.default_local_dir={json.dumps(str(output / 'checkpoints'))}",
        f"trainer.rollout_data_dir={json.dumps(str(output / 'rollouts'))}",
        f"hydra.run.dir={json.dumps(str(output / 'hydra'))}",
        "hydra.job.chdir=false",
    ])
    if mode != "off":
        overrides.append("++ray_kwargs.ray_init.runtime_env.worker_process_setup_hook=postsim.experiments.verl_probe.install_worker_probe")
        for key, value in (("POSTSIM_PROBE_DIR", str(output / "observations")), ("POSTSIM_PROBE_MODE", mode)):
            overrides.append(f"++ray_kwargs.ray_init.runtime_env.env_vars.{key}={json.dumps(value)}")
        if mode == "breakdown" and os.getenv("POSTSIM_HOST_PROBE") == "1":
            overrides.append('++ray_kwargs.ray_init.runtime_env.env_vars.POSTSIM_HOST_PROBE="1"')
        if mode == "breakdown" and os.getenv("POSTSIM_STAGE_PROBE") == "1":
            overrides.append('++ray_kwargs.ray_init.runtime_env.env_vars.POSTSIM_STAGE_PROBE="1"')
    return overrides


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--gpus", required=True, help="Physical indices; an explicit subset of at most 4")
    parser.add_argument("--output", type=Path, required=True, help="New evidence directory")
    parser.add_argument("--microbatch", type=int, default=1)
    parser.add_argument("--capture-sizes", help="Comma-separated reduced capture set; omit for vLLM defaults")
    parser.add_argument("--probe-mode", choices=("off", "timing", "observe", "diagnostic", "breakdown"), default="observe")
    parser.add_argument("--run", action="store_true", help="Start GPU work only after source/config/device checks")
    parser.add_argument("--allow-shared", action="store_true", help="Permit the shared two-card run authorized by the user")
    parser.add_argument("--timeout-seconds", type=int, default=1800)
    args = parser.parse_args(argv)
    manifest, manifest_path = None, None
    try:
        indices = parse_gpus(args.gpus)
        if args.microbatch < 1 or args.timeout_seconds < 1:
            raise ValueError("Microbatch and timeout must be positive")
        captures = None if args.capture_sizes is None else [int(x) for x in args.capture_sizes.split(",")]
        if captures is not None and (not captures or min(captures) < 1 or captures != sorted(set(captures))):
            raise ValueError("Capture sizes must be increasing, distinct positive integers")
        config_path, output = args.config.resolve(), args.output.resolve()
        config = json.loads(config_path.read_text())
        repository = (config_path.parent / config["repository"]).resolve()
        commit = subprocess.run(["git", "-C", str(repository), "rev-parse", "HEAD"],
                                capture_output=True, text=True, check=True).stdout.strip()
        if commit != VERL_COMMIT:
            raise ValueError(f"This probe was checked against {VERL_COMMIT}, found {commit}")
        packages = {}
        for name in EXPECTED_PACKAGES:
            try:
                packages[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                packages[name] = None
        overrides = build_overrides(config, config_path, output, indices, args.microbatch, captures, args.probe_mode)
        output.mkdir(parents=True, exist_ok=False)
        source = Path(__file__).resolve().parents[2]
        env = os.environ.copy()
        env.update(PYTHONPATH=os.pathsep.join((str(source), str(repository))), CUDA_VISIBLE_DEVICES="",
                   CUDA_DEVICE_ORDER="PCI_BUS_ID",
                   OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   MAX_JOBS="4", NVCC_THREADS="1", TORCHINDUCTOR_COMPILE_THREADS="4",
                   TOKENIZERS_PARALLELISM="false", PYTHONDONTWRITEBYTECODE="1")
        cuda_toolkit = Path(sys.prefix) / "lib/python3.12/site-packages/nvidia/cu13"
        if (cuda_toolkit / "bin/nvcc").exists():
            env.update(CUDA_HOME=str(cuda_toolkit), LD_LIBRARY_PATH=str(cuda_toolkit / "lib"))
            env["PATH"] = os.pathsep.join((str(Path(sys.executable).parent), str(cuda_toolkit / "bin"), env["PATH"]))
        env.pop("RAY_ADDRESS", None)
        command = ["nice", "-n", "10", sys.executable, "-m", "postsim.experiments.verl_driver", *overrides]
        manifest = {"scope": "real verl runtime preparation; not a simulator validation",
                    "status": "prepared", "verl_commit": commit, "packages": packages,
                    "source_config": str(config_path), "source_config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
                    "probe_sha256": hashlib.sha256(Path(__file__).with_name("verl_probe.py").read_bytes()).hexdigest(),
                    "gpus": indices, "microbatch": args.microbatch, "capture_sizes": captures,
                    "allow_shared": args.allow_shared,
                    "probe_mode": args.probe_mode, "command": command, "overrides": overrides,
                    "cuda_context_created_by_preparation": False}
        manifest_path = output / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        if any(packages[name] != version for name, version in EXPECTED_PACKAGES.items()):
            if args.run:
                raise ValueError("Pinned runtime dependencies are missing or differ; see manifest.json")
            manifest["status"] = "runtime_dependencies_not_ready"
        else:
            with (output / "resolved_config.yaml").open("w") as stream:
                result = subprocess.run(command + ["--cfg", "job", "--resolve"], cwd=repository, env=env,
                                        stdout=stream, stderr=subprocess.PIPE, text=True, timeout=120)
            (output / "configuration.log").write_text(result.stderr)
            if result.returncode:
                raise ValueError("Hydra configuration composition failed; see configuration.log")
            manifest["status"] = "configuration_composed"
        if args.run:
            devices = gpu_snapshot()
            if args.allow_shared:
                if len(indices) > 2:
                    raise ValueError("Shared-device authorization covers at most two cards")
                if any(i not in devices for i in indices):
                    raise ValueError("Unknown physical GPU index")
            else:
                require_idle(indices, devices)
            uuids = ",".join(devices[i]["uuid"] for i in indices)
            env.update(CUDA_VISIBLE_DEVICES=",".join(str(i) for i in indices), POSTSIM_GPU_UUIDS=uuids,
                       POSTSIM_PROBE_DIR=str(output / "observations"), POSTSIM_PROBE_MODE=args.probe_mode)
            command.append(f"++ray_kwargs.ray_init.runtime_env.env_vars.POSTSIM_GPU_UUIDS={json.dumps(uuids)}")
            manifest.update(status="running", gpu_preflight={i: devices[i] for i in indices},
                            all_gpu_preflight=devices, command=command)
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
            with (output / "runtime.log").open("w") as stream:
                process = subprocess.Popen(command, cwd=repository, env=env, stdout=stream,
                                           stderr=subprocess.STDOUT, start_new_session=True)
                manifest["driver_pid"] = process.pid
                manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
                try:
                    returncode = process.wait(timeout=args.timeout_seconds)
                except (subprocess.TimeoutExpired, KeyboardInterrupt):
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait(timeout=5)
                    manifest.update(status="interrupted_or_timed_out", returncode=process.returncode)
                    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
                    raise
            manifest.update(status="completed" if returncode == 0 else "runtime_failed", returncode=returncode)
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        print(json.dumps({"status": manifest["status"], "manifest": str(manifest_path)}, indent=2))
        return 0 if manifest["status"] != "runtime_failed" else 2
    except (ValueError, OSError, KeyError, subprocess.SubprocessError) as exc:
        if manifest_path is not None:
            if manifest["status"] != "interrupted_or_timed_out":
                manifest["status"] = "preparation_or_launch_failed"
            manifest["error"] = f"{type(exc).__name__}: {exc}"
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        print(f"PostSim residency: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
