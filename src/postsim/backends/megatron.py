"""Prepare the pinned verl/Megatron layout in its isolated CPU environment."""
import json
import os
from pathlib import Path
import subprocess

from ..errors import BackendFailure
from ..workload import Workload


class VerlMegatronSource:
    def __init__(self, repository, python):
        self.repository, self.python = Path(repository).resolve(), Path(python).absolute()

    def generate_task(self, task, ranks, output):
        algorithm = "ppo" if task["verl"].get("algorithm.adv_estimator", "gae") == "gae" else "grpo"
        Workload(task["workload"]["rounds"], algorithm=algorithm)
        output = Path(output).resolve()
        output.mkdir(parents=True, exist_ok=False)
        (output / "input.json").write_text(json.dumps({"task": task, "ranks": ranks}))
        vendor = Path(__file__).resolve().parents[3] / "related_work_code/megatron_bridge/src"
        env = os.environ | dict(CUDA_VISIBLE_DEVICES="", NO_VCS_VERSION="1", OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", GLOO_SOCKET_IFNAME="lo",
            PYTHONDONTWRITEBYTECODE="1",
            PYTHONPATH=os.pathsep.join((str(vendor), str(self.repository), str(Path(__file__).parents[2]))))
        with (output / "source.log").open("w") as log:
            try:
                result = subprocess.run([str(self.python), "-m", "postsim.backends._verl_megatron", str(output)],
                    env=env, stdout=log, stderr=subprocess.STDOUT, timeout=240)
            except subprocess.TimeoutExpired as exc:
                raise BackendFailure(f"Megatron CPU preparation timed out; see {output / 'source.log'}") from exc
        if result.returncode:
            raise BackendFailure(f"Megatron CPU preparation failed; see {output / 'source.log'}")
        return json.loads((output / "workload.json").read_text())
