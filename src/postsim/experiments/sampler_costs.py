"""Measure the existing vLLM sampler at the selected GRPO sampling contract."""
import argparse
import json
import random
import statistics
from pathlib import Path
import tempfile
import time

from .runtime_breakdown import union_us


def sampling_input(torch, sequences, vocab, *, greedy):
    import numpy as np
    from vllm import SamplingParams
    from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
    from vllm.v1.worker.gpu.sample.sampler import Sampler
    from vllm.v1.worker.gpu.states import RequestState

    device = torch.device("cuda")
    states = RequestState(32, 1536, 1024, 0, vocab, device)
    sampler = Sampler(32, vocab, device, states, logprobs_mode="processed_logprobs",
                      num_speculative_tokens=1, use_fp64_gumbel=False)
    batch = InputBatch.make_dummy(sequences, sequences, InputBuffers(32, 1024, device))
    params = (SamplingParams(temperature=0, max_tokens=1024) if greedy else
              SamplingParams(temperature=0.7, top_k=20, top_p=0.8,
                             logprobs=0, max_tokens=1024))
    history = 256
    for request_id in batch.req_ids:
        states.add_request(request_id, history, [1] * history, history, 1024)
        sampler.add_request(states.req_id_to_index[request_id], history, params)
    states.apply_staged_writes()
    sampler.apply_staged_writes()
    # Native slots are allocated from the end; dummy batches start from zero.
    batch.idx_mapping_np = np.array(
        [states.req_id_to_index[r] for r in batch.req_ids], dtype=np.int32)
    batch.idx_mapping = torch.tensor(batch.idx_mapping_np, device=device)
    batch.expanded_idx_mapping = batch.idx_mapping
    batch.positions.fill_(history)
    batch.seq_lens.fill_(history + 1)
    batch.seq_lens_cpu_upper_bound.fill_(history + 1)
    batch.num_computed_tokens_np.fill(history)
    batch.prefill_len_np.fill(history)
    batch.num_computed_prefill_tokens_np.fill(history)
    batch.input_ids.fill_(1)
    return sampler, batch


def check_output(torch, output, sequences, *, greedy):
    if tuple(output.sampled_token_ids.shape) != (sequences, 1):
        raise RuntimeError("V2 sampler did not return one token per request")
    logprobs = output.logprobs_tensors
    if greedy:
        if logprobs is not None:
            raise RuntimeError("Greedy baseline unexpectedly returned logprobs")
    elif (logprobs is None or tuple(logprobs.logprobs.shape) != (sequences, 1)
          or tuple(logprobs.selected_token_ranks.shape) != (sequences,)
          or not torch.isfinite(logprobs.logprobs).all().item()):
        raise RuntimeError("GRPO sampling requires finite sampled-token logprobs and ranks")


def measure(torch, sampler, logits, metadata, repeats):
    for _ in range(5):
        sampler(logits, metadata)
    torch.cuda.synchronize()
    start = time.perf_counter_ns()
    for _ in range(repeats):
        sampler(logits, metadata)
    torch.cuda.synchronize()
    eager_wall_us = (time.perf_counter_ns() - start) / 1000 / repeats
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                           torch.profiler.ProfilerActivity.CUDA]) as profile:
        for _ in range(repeats):
            sampler(logits, metadata)
        torch.cuda.synchronize()
    with tempfile.TemporaryDirectory(prefix="postsim-sampler-") as directory:
        trace = Path(directory) / "trace.json"
        profile.export_chrome_trace(str(trace))
        events = [event for event in json.loads(trace.read_text())["traceEvents"]
                  if event.get("ph") == "X" and event.get("cat") in
                  ("kernel", "gpu_memcpy", "gpu_memset")]
    if not events:
        raise RuntimeError("Profiler did not capture GPU activity")
    return {"time_us": union_us([(e["ts"], e["ts"] + e["dur"]) for e in events]) / repeats,
            "eager_wall_us": eager_wall_us, "gpu_events": len(events),
            "gpu_kernel_names": sorted({e["name"] for e in events})}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sequences", type=int, nargs="+", default=[1, 4, 8])
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--vocab-sizes", type=int, nargs="+")
    parser.add_argument("--modes", choices=("greedy", "grpo"), nargs="+", default=["grpo"])
    parser.add_argument("--measurement-rounds", type=int, default=1)
    args = parser.parse_args(argv)
    import torch
    import vllm

    if torch.cuda.device_count() != 1:
        raise ValueError("Select exactly one GPU with CUDA_VISIBLE_DEVICES")
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.repeats < 1 or args.measurement_rounds < 1 or any(n < 1 or n > 32 for n in args.sequences):
        raise ValueError("Expected positive repeats and sequence counts in [1, 32]")
    if args.vocab_sizes and any(n < 1 for n in args.vocab_sizes):
        raise ValueError("Vocabulary sizes must be positive")
    torch.manual_seed(42)
    modes = ([(mode, vocab, mode == "greedy") for vocab in args.vocab_sizes for mode in args.modes]
             if args.vocab_sizes else [("greedy_sharded", 75968, True),
                                       ("greedy_full", 151936, True),
                                       ("grpo_full", 151936, False)])
    cases = [(sequences, name, vocab, greedy) for sequences in args.sequences for name, vocab, greedy in modes]
    observations = {}
    rng = random.Random(42)
    for trial in range(args.measurement_rounds):
        # Interleave shapes across trials so size is not tied to measurement order.
        order = list(cases)
        if args.measurement_rounds > 1:
            rng.shuffle(order)
        for sequences, name, vocab, greedy in order:
            sampler, batch = sampling_input(torch, sequences, vocab, greedy=greedy)
            logits = torch.randn((sequences, vocab), dtype=torch.bfloat16, device="cuda")
            check_output(torch, sampler(logits, batch), sequences, greedy=greedy)
            row = measure(torch, sampler, logits, batch, args.repeats)
            observations.setdefault((name, sequences, vocab), []).append(row)
            print(json.dumps({"mode": name, "sequences": sequences, "vocab_size": vocab,
                              "trial": trial, **{k: v for k, v in row.items() if k != "gpu_kernel_names"}}), flush=True)
            implementation = type(sampler).__module__ + "." + type(sampler).__name__
            del sampler, batch, logits
    rows = []
    for (name, sequences, vocab), samples in observations.items():
        rows.append({"mode": name, "sequences": sequences, "vocab_size": vocab,
                     "time_us": statistics.median(r["time_us"] for r in samples),
                     "eager_wall_us": statistics.median(r["eager_wall_us"] for r in samples),
                     "samples_us": [r["time_us"] for r in samples],
                     "gpu_events": [r["gpu_events"] for r in samples],
                     "gpu_kernel_names": sorted({k for r in samples for k in r["gpu_kernel_names"]})})
    result = {"hardware": torch.cuda.get_device_name(0), "torch": torch.__version__,
              "vllm": vllm.__version__, "cuda": torch.version.cuda, "repeats": args.repeats,
              "implementation": implementation, "measurement_rounds": args.measurement_rounds,
              "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
              "sampling": {"temperature": 0.7, "top_k": 20, "top_p": 0.8,
                           "logprobs": 0, "logprobs_mode": "processed_logprobs"},
              "measurement": "GPU active interval union per call; eager wall time is diagnostic only",
              "limits": ["BF16 random logits; no model, TP communication or CPU output processing",
                         "Native V2 request/input state with a fixed 256-token history and no penalties",
                         "Sampler consumes full gathered vocabulary, regardless of TP degree"],
              "rows": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
