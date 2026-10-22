"""Prepare the selected Qwen3 operator grid through real verl CPU batching."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

from postsim.backends.fsdp2 import VerlFSDP2Source
from postsim.workload import Workload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", type=Path, required=True)
    parser.add_argument("--runtime-config", type=Path, required=True)
    parser.add_argument("--repository", type=Path, required=True)
    parser.add_argument("--python", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from omegaconf import OmegaConf

    scope = json.loads(args.scope.read_text())
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    rounds = []
    for lengths in scope["profile_sequence_lengths"]:
        samples = [{"sample_id": f"s{i}", "group_id": f"g{i // 4}",
                    "prompt_tokens": scope["profile_prompt_tokens"],
                    "output_tokens": length - scope["profile_prompt_tokens"], "reward": i % 2}
                   for i, length in enumerate(lengths)]
        rounds.append({"samples": samples, "training": {"epochs": [[[s["sample_id"] for s in samples]]]}})
    (output / "input.json").write_text(json.dumps({"rounds": rounds}, indent=2) + "\n")
    workload = Workload(rounds)
    combined = None
    for index, microbatch in enumerate(scope["microbatches"]):
        config = OmegaConf.load(args.runtime_config)
        config.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu = microbatch
        config.actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu = microbatch
        config.actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu = microbatch
        path = output / f"runtime_mb{microbatch}.yaml"
        OmegaConf.save(config, path)
        source = VerlFSDP2Source(args.repository, args.python).generate(
            workload, path, args.model, scope["ranks"], output / f"mb{microbatch}")
        if combined is None:
            combined = deepcopy(source)
        else:
            if any(source[key] != combined[key] for key in ("model", "settings", "publication")):
                raise ValueError("Profile sources must share the same model, compute policy and layout")
            offset = index * len(rounds)
            combined["steps"].extend(dict(step, round_id=step["round_id"] + offset) for step in source["steps"])
            combined["forwards"].extend(dict(f, round_id=f["round_id"] + offset) for f in source["forwards"])
    combined["scope"] = scope["scope"]
    combined["profiling_scope"] = scope
    (output / "workload.json").write_text(json.dumps(combined, indent=2) + "\n")
    print(json.dumps({"source": str(output / "workload.json"), "rounds": len(combined["steps"]),
                      "microbatches": scope["microbatches"]}))


if __name__ == "__main__":
    main()
