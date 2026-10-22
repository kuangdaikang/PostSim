#!/usr/bin/env python3
"""Check native ASTRA dynamic graph injection; synthetic costs, no GRPO model."""
from __future__ import annotations

import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent / "related_work_code/llmservingsim"
ASTRA = REPO / "astra-sim"
STAGES = (("generation_fixture", 1000), ("update_1_fixture", 2000),
          ("update_2_fixture", 3000), ("publication_fixture", 500))


def write_graph(prefix: Path, name: str, duration_ns: int) -> None:
    from chakra.schema.protobuf.et_def_pb2 import COMP_NODE, GlobalMetadata, Node
    from chakra.src.third_party.utils.protolib import encodeMessage

    # This pinned ASTRA fork consumes duration_micros as nanoseconds.
    node = Node(id=1, name=name, type=COMP_NODE, duration_micros=duration_ns)
    with prefix.with_suffix(".0.et").open("wb") as stream:
        encodeMessage(stream, GlobalMetadata(version="0.0.4"))
        encodeMessage(stream, node)


def check(configs: Path, output: Path) -> dict:
    sys.path.insert(0, str(REPO))
    from serving.core.controller import Controller

    binary = ASTRA / "build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Unaware"
    if not binary.is_file():
        raise FileNotFoundError(f"Build the pinned CPU backend first: {binary}")
    paths = {
        "system": configs / "system/system.json",
        "network": configs / "network/network.yml",
        "memory": configs / "memory/memory_expansion.json",
    }
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    # Avoid silently replacing prior validation evidence.
    output.mkdir(parents=True, exist_ok=False)
    prefixes = []
    for name, duration in STAGES:
        prefix = output / name
        write_graph(prefix, name, duration)
        prefixes.append(prefix)
    command = [str(binary), "--start-npu-ids=0", "--end-npu-ids=0",
               f"--workload-configuration={prefixes[0]}",
               *[f"--{key}-configuration={path}" for key, path in paths.items()]]
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    process = subprocess.Popen(command, cwd=ASTRA, env=env, text=True,
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, bufsize=1)
    lines: queue.Queue[str | None] = queue.Queue()
    transcript = []

    def reader() -> None:
        try:
            for line in process.stdout:
                transcript.append(line)
                lines.put(line)
        finally:
            lines.put(None)

    thread = threading.Thread(target=reader, daemon=True)
    thread.start()
    controller = Controller(1)
    reports = []
    last_report = None
    deadline = time.monotonic() + 20
    try:
        # This loop exchanges native IPC messages; the C++ backend owns time.
        for index, (name, duration) in enumerate(STAGES):
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("Native backend protocol timed out")
                try:
                    line = lines.get(timeout=remaining)
                except queue.Empty as exc:
                    raise TimeoutError("Native backend protocol timed out") from exc
                if line is None:
                    raise RuntimeError("Backend exited before the next handshake")
                parsed = controller.parse_output(line)
                if parsed is not None:
                    last_report = parsed
                if "Waiting" in line:
                    break
            expected = sum(cost for _, cost in STAGES[:index + 1])
            if last_report is None or last_report["sys"] != 0:
                raise AssertionError(f"Missing completion report for {name}")
            if last_report["id"] != index or last_report["cycle"] != expected:
                raise AssertionError((name, last_report, expected))
            reports.append({"stage": name, "native_iteration": index,
                            "cost_ns": duration, "completed_ns": last_report["cycle"]})
            message = str(prefixes[index + 1]) if index + 1 < len(STAGES) else "exit"
            process.stdin.write(message + "\n")
            process.stdin.flush()
            last_report = None
        process.stdin.close()
        returncode = process.wait(timeout=5)
        thread.join(timeout=2)
        if returncode:
            raise RuntimeError(f"Backend exited with status {returncode}")
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=2)
        thread.join(timeout=2)
        (output / "backend.log").write_text("".join(transcript))

    result = {
        "scope": "native dynamic injection and time-unit check; synthetic cost graphs",
        "backend": "LLMServingSim ASTRA fork, congestion-unaware",
        "clock_owner": "native C++ backend",
        "duration_micros_unit_in_this_fork": "ns",
        "completions": reports,
        "total_ns": reports[-1]["completed_ns"],
        "limitations": [
            "No real generation, optimizer or parameter transfer is simulated here.",
            "No post-training version ledger or allocation lifecycle has been validated.",
            "No concurrent-role contention or fine-grained callback is tested.",
        ],
    }
    (output / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs", type=Path, required=True,
                        help="Configuration directory produced by the native single-instance example")
    parser.add_argument("--output", type=Path, required=True,
                        help="Fresh directory for tiny graphs, protocol log and result")
    args = parser.parse_args()
    print(json.dumps(check(args.configs.resolve(), args.output.resolve()), indent=2))
