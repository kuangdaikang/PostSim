"""Inspect real verl batching and Qwen3/FSDP2 layout without loading weights."""
from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import tempfile

from ..errors import BackendFailure
from ..workload import Workload


class VerlFSDP2Source:
    def __init__(self, repository: Path, python: Path):
        self.repository = repository.resolve()
        self.python = python.absolute()  # Resolving the venv symlink would select the system interpreter.

    def generate(self, workload, runtime_config: Path, model: Path, ranks: int, output: Path) -> dict:
        return self._generate(workload, ranks, output, {
            "runtime_config": str(runtime_config.resolve()), "model": str(model.resolve())})

    def generate_task(self, task: dict, ranks: int, output: Path) -> dict:
        algorithm = "ppo" if task["verl"].get("algorithm.adv_estimator", "gae") == "gae" else "grpo"
        return self._generate(Workload(task["workload"]["rounds"], algorithm=algorithm), ranks, output, {"task": task})

    def _generate(self, workload, ranks, output, inputs):
        if type(ranks) is not int or ranks < 1:
            raise ValueError("ranks must be a positive integer")
        for round_input in workload.rounds:
            for epoch in round_input.epochs:
                if any(len(batch) % ranks for batch in epoch):
                    raise ValueError("Each supplied global minibatch must divide evenly across DP ranks")
        output.mkdir(parents=True, exist_ok=False)
        env = os.environ.copy()
        env.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                   MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1", GLOO_SOCKET_IFNAME="lo",
                   PYTHONPATH=os.pathsep.join((str(self.repository), str(Path(__file__).parents[2]))))
        with tempfile.TemporaryDirectory(prefix="postsim-verl-batches-") as temporary:
            root = Path(temporary)
            request = {"rounds": [asdict(entry) for entry in workload.rounds], "ranks": ranks,
                       "output": str(output.resolve()), **inputs}
            (root / "input.json").write_text(json.dumps(request))
            command = ["nice", "-n", "10", str(self.python), "-m", "postsim.backends._verl_fsdp2", str(root)]
            with (output / "source.log").open("w") as log:
                try:
                    process = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=180)
                except subprocess.TimeoutExpired as exc:
                    raise BackendFailure(f"verl CPU inspection timed out; see {output / 'source.log'}") from exc
            if process.returncode:
                raise BackendFailure(f"verl CPU inspection failed; see {output / 'source.log'}")
            result = json.loads((root / "output.json").read_text())
        (output / "workload.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        return result
