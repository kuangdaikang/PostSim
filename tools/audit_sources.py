#!/usr/bin/env python3
"""Read-only source contract audit. Does not import or run the inspected projects."""
from __future__ import annotations
import ast
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ROOT.parent / "related_work_code"
REPOSITORIES = ("verl", "frontier", "vidur", "realhf", "simai",
                "astra_sim", "llmservingsim", "proteus")
TARGETS = (
    ("verl", "verl/trainer/ppo/v1/trainer_sync.py", "PPOTrainerSync"),
    ("verl", "verl/trainer/ppo/v1/agent_loop_tq.py", "AgentLoopWorkerTQ"),
    ("verl", "verl/checkpoint_engine/base.py", "CheckpointEngineManager"),
    ("frontier", "frontier/simulator.py", "Simulator"),
    ("frontier", "frontier/cluster_simulator.py", "ClusterSimulator"),
    ("vidur", "vidur/simulator.py", "Simulator"),
    ("llmservingsim", "serving/core/controller.py", "Controller"),
    ("proteus", "proteus/simulator/simulator.py", "Simulator"),
)

def git(repo: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repo), *args], text=True, stderr=subprocess.PIPE
    ).strip()

def audit() -> dict:
    repositories = {}
    interfaces = []
    for name in REPOSITORIES:
        path = SOURCES / name
        if not (path / ".git").exists():
            repositories[name] = {"status": "missing"}
            continue
        repositories[name] = {
            "status": "present",
            "origin": git(path, "remote", "get-url", "origin"),
            "commit": git(path, "rev-parse", "HEAD"),
            "dirty": bool(git(path, "status", "--porcelain")),
            "submodule_status": git(path, "submodule", "status").splitlines(),
        }
    for repo, relative, class_name in TARGETS:
        path = SOURCES / repo / relative
        record = {"repo": repo, "path": relative, "class": class_name}
        if not path.is_file():
            interfaces.append({**record, "status": "missing_file"})
            continue
        data = path.read_bytes()
        tree = ast.parse(data.decode("utf-8"), filename=str(path))
        cls = next(
            (node for node in tree.body if isinstance(node, ast.ClassDef)
             and node.name == class_name), None
        )
        if cls is None:
            interfaces.append({**record, "status": "missing_class"})
            continue
        methods = []
        for node in cls.body:
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if node.name.startswith("_"):
                continue
            methods.append({
                "name": node.name,
                "line": node.lineno,
                "async": isinstance(node, ast.AsyncFunctionDef),
                "decorators": [ast.unparse(value) for value in node.decorator_list],
            })
        interfaces.append({
            **record, "status": "parsed", "line": cls.lineno,
            "sha256": hashlib.sha256(data).hexdigest(), "public_methods": methods,
        })
    return {
        "scope": "static direct class methods; not an execution or integration test",
        "repositories": repositories,
        "interfaces": interfaces,
    }

if __name__ == "__main__":
    result = audit()
    print(json.dumps(result, ensure_ascii=False, indent=2))
    incomplete = any(item["status"] != "present"
                     for item in result["repositories"].values())
    incomplete |= any(item["status"] != "parsed"
                      for item in result["interfaces"])
    raise SystemExit(1 if incomplete else 0)
