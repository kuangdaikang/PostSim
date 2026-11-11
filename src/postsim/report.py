"""Compact metrics from the existing execution records; no timing model."""
from collections import defaultdict
import json
from pathlib import Path


def _distribution(values):
    values = sorted(values)
    if not values:
        return {"count": 0, "mean_ns": None, "p50_ns": None, "p95_ns": None, "max_ns": None}

    def percentile(fraction):
        position = (len(values) - 1) * fraction
        lower = int(position)
        upper = min(lower + 1, len(values) - 1)
        return values[lower] + (values[upper] - values[lower]) * (position - lower)

    return {"count": len(values), "mean_ns": sum(values) / len(values),
            "p50_ns": percentile(.5), "p95_ns": percentile(.95), "max_ns": values[-1]}


def _throughput(requests, duration_ns):
    tokens = sum(r["output_tokens"] for r in requests)
    return {"window_ns": duration_ns, "completed_requests": len(requests),
            "input_tokens": sum(r["input_tokens"] for r in requests), "output_tokens": tokens,
            "requests_per_s": len(requests) * 1e9 / duration_ns if duration_ns else None,
            "output_tokens_per_s": tokens * 1e9 / duration_ns if duration_ns else None}


def _work_record():
    return {"nodes": 0, "gpu_compute_service_ns": 0, "host_service_ns": 0,
            "collective_payload_bytes": {}, "memory_transfer_bytes": 0}


def _add_work(record, kind, duration=0, payload=0):
    record["nodes"] += 1
    if kind in ("compute", "host"):
        record["gpu_compute_service_ns" if kind == "compute" else "host_service_ns"] += duration
    elif kind in ("transfer", "memory_load", "memory_store"):
        record["memory_transfer_bytes"] += payload
    else:
        amounts = record["collective_payload_bytes"]
        amounts[kind] = amounts.get(kind, 0) + payload


def _training_work(directory):
    graphs = sorted((directory / "training").glob("graph_*.txt"))
    by_rank = defaultdict(_work_record)
    for path in graphs:
        with path.open() as stream:
            header = next(stream).split()
            if header[0] != "POSTSIM_DAG_V4":
                raise ValueError(f"Unsupported training graph format: {header[0]}")
            for _ in range(int(header[3]) + int(header[4])):
                next(stream)
            for line in stream:
                fields = line.split()
                _add_work(by_rank[fields[1]], fields[2], int(fields[3]), int(fields[4]))
    return {"status": "available" if graphs else "not_available", "graphs": len(graphs),
            "by_rank": dict(by_rank)}


def _inference_work(directory, inference, role_directory):
    paths = list((directory / role_directory / "inputs/workload").glob("**/instance*_batch*/*.et"))
    if not paths:
        return {"status": "not_available", "reason": "Inference execution graphs were not retained"}
    from chakra.schema.protobuf.et_def_pb2 import (ALL_GATHER, ALL_REDUCE, REDUCE_SCATTER,
        COMM_COLL_NODE, COMP_NODE, MEM_LOAD_NODE, MEM_STORE_NODE, GlobalMetadata, Node)
    from chakra.src.third_party.utils.protolib import decodeMessage

    collectives = {ALL_GATHER: "all_gather", ALL_REDUCE: "all_reduce", REDUCE_SCATTER: "reduce_scatter"}
    by_rank = defaultdict(_work_record)
    for path in paths:
        record = by_rank[path.name.split(".")[-2]]
        with path.open("rb") as stream:
            decodeMessage(stream, GlobalMetadata())
            node = Node()
            while decodeMessage(stream, node):
                attrs = {attr.name: attr for attr in node.attr}
                if node.type == COMP_NODE:
                    host = attrs.get("is_cpu_op")
                    # The pinned ASTRA fork consumes this field in ns, despite its name.
                    _add_work(record, "host" if host and host.bool_val else "compute", node.duration_micros)
                elif node.type == COMM_COLL_NODE:
                    _add_work(record, collectives.get(attrs["comm_type"].int64_val, "other_collective"),
                              payload=attrs["comm_size"].int64_val)
                elif node.type in (MEM_LOAD_NODE, MEM_STORE_NODE):
                    _add_work(record, "transfer", payload=attrs["tensor_size"].uint64_val)
                node = Node()
    # ET host durations exclude lookahead already performed under the preceding batch.
    # Report total CPU service rather than confusing the exposed remainder with work.
    host_service = defaultdict(int)
    for batch in inference.get("batches", []):
        for host in batch.get("host_services", []):
            host_service[str(host["rank"])] += host["service_ns"]
    for rank, duration in host_service.items():
        by_rank[rank]["host_service_ns"] = duration
    return {"status": "available", "rank_graphs": len(paths), "by_rank": dict(by_rank)}


def build_report(directory, summary, config, events):
    """Events may be an in-memory list or a streaming reader of events.jsonl."""
    rounds, phases = {}, {}
    active = None
    for event in events:
        command = event.get("command")
        if command is not None:
            key = (command["round_id"], command["role"])
            active = key
            phase = phases.setdefault(key, {"role": key[1], "duration_ns": 0,
                "completed": False, "peak_used_bytes": {}})
            rounds.setdefault(key[0], {"round_id": key[0], "completed": False, "phases": []})
        if active is not None:
            used = event.get("used_bytes", event.get("storage", {}).get("used_bytes", {}))
            peaks = phases[active]["peak_used_bytes"]
            for device, amount in used.items():
                peaks[device] = max(peaks.get(device, 0), amount)
        if event["event"] == "completed":
            completion = event["completion"]
            phase.update(start_ns=completion["start_ns"], end_ns=completion["end_ns"],
                         duration_ns=completion["end_ns"] - completion["start_ns"], completed=True)
            if command["role"] == "publish":
                rounds[command["round_id"]]["completed"] = True
    requests = summary.get("generation", {}).get("requests", [])
    generation = summary.get("generation", {})
    reward = summary.get("native_roles", {}).get("score", {})
    peak_sources = [("generate", generation),
                    *(("generate", generation.get(name) or {}) for name in ("planning", "media_input"))]
    if "inference" in reward:
        peak_sources += [("score", reward), ("score", reward["inference"]),
                         ("score", reward["inference"].get("media_input") or {})]
    for role, component in peak_sources:
        for round_id, peaks in component.get("round_peak_bytes", {}).items():
            phase = phases.get((int(round_id), role))
            if phase is not None:
                for device, amount in peaks.items():
                    phase["peak_used_bytes"][device] = max(phase["peak_used_bytes"].get(device, 0), amount)
    phase_totals = defaultdict(int)
    for (round_id, role), phase in phases.items():
        rounds[round_id]["phases"].append(phase)
        phase_totals[role] += phase["duration_ns"]
    for round_id, row in rounds.items():
        completed = [p for p in row["phases"] if p["completed"]]
        row["duration_ns"] = sum(p["duration_ns"] for p in completed)
        row["start_ns"] = min((p["start_ns"] for p in completed), default=None)
        row["end_ns"] = max((p["end_ns"] for p in completed), default=None)
        row["peak_used_bytes"] = {device: max(p["peak_used_bytes"].get(device, 0) for p in row["phases"])
                                  for device in config["storage"]["capacities"]}
        own_requests = [r for r in requests if r["request"]["round_id"] == round_id]
        row["throughput"] = _throughput(own_requests, row["duration_ns"])
        row["generation_throughput"] = _throughput(own_requests,
            sum(p["duration_ns"] for p in completed if p["role"] == "generate"))
    storage = summary["storage"]
    memory = generation.get("memory", {})
    kv = {"status": "not_available"}
    if memory:
        pools = [{"instance_id": item["instance_id"], "ranks": item["ranks"],
                  "pool_bytes_per_rank": item["kv_pool_bytes"], "capacity_blocks": item["kv_capacity_blocks"],
                  "bytes_per_block_per_rank": item["bytes_per_block"],
                  "peak_used_blocks": item["peak_kv_used_blocks"],
                  "final_used_blocks": item["final_kv_used_blocks"]} for item in memory["instances"]]
        kv = {"status": "available", "instances": pools,
              "scope": "Each instance has its own KV pool, sharded over its TP ranks; summary capacity/peak are the largest single-instance values, not a sum of peaks at different times. Physical reservations are already in storage",
              "capacity_blocks": max(item["capacity_blocks"] for item in pools),
              "peak_used_blocks": max(item["peak_used_blocks"] for item in pools),
              "final_used_blocks": max(item["final_used_blocks"] for item in pools),
              "preemptions": generation["num_preemptions"], "recompute_tokens": generation["recompute_tokens"]}
    report = {
        "schema_version": 2, "framework": "PostSim", "version": summary["version"],
        "configuration_file": "config.json",
        "simulation": {key: summary[key] for key in ("status", "diagnosis", "scope", "completed_rounds")},
        "capacity": {"status": "failed" if summary["status"] == "capacity_exceeded" else
                     "passed" if summary["status"] == "completed" else "incomplete",
                     "scope": "Modeled major-object admission; not allocator reserved memory or device-total OOM prediction"},
        "timing": {"total_ns": summary["total_ns"], "phase_totals_ns": dict(phase_totals),
                   "scope": "Completed phases; total also includes work before a stopped run"},
        "throughput": {"whole_run": _throughput(requests, summary["total_ns"]),
                       "generation_windows": _throughput(requests, phase_totals.get("generate", 0)),
                       "scope": "Completed unique sample outputs, not multiplied by TP ranks; generation excludes sleep/publication"},
        "requests": {"status": "available" if generation else "not_available",
                     "latency": _distribution([r["latency_ns"] for r in requests]),
                     "ttft": _distribution([r["ttft_ns"] for r in requests]),
                     "tpot": _distribution([r["tpot_ns"] for r in requests if r["output_tokens"] > 1]),
                     "scope": "Scheduler arrival to modeled token completion; no external client/RPC latency"},
        "storage": {"capacity_bytes": config["storage"]["capacities"],
                    "final_used_bytes": storage["used_bytes"], "peak_used_bytes": storage["peak_bytes"],
                    "scope": "Major-object ledger including reservations; not torch allocated/reserved or NVML device usage"},
        "kv_cache": kv,
        "work": {"training_and_transitions": _training_work(directory),
                 "generation": _inference_work(directory, generation, "generation"),
                 "scope": "Submitted DAG workload per rank; service sums may overlap and are not elapsed time. Collective payloads are backend inputs, not physical link traffic; memory bytes are explicit transfer nodes only"},
        "resource_utilization": {"status": "not_available", "reason": "Service sums do not measure device busy-time unions"},
        "limitations": summary["limitations"],
        "accuracy": {"status": "not_assessed", "reason": "A simulation report is not an independent comparison with native execution"},
    }
    if generation.get("communication"):
        report["communication"] = {"generation": generation["communication"]}
    controller = summary.get("native_roles", {}).get("advantage", {})
    if controller.get("gae"):
        report["work"]["controller"] = {"gae_returns": controller["gae"],
            "scope": "One CPU estimate per round, already included in the advantage phase; not an additional elapsed-time charge"}
    whole, generated = report["throughput"]["whole_run"], report["throughput"]["generation_windows"]
    metrics = {"status": summary["status"], "algorithm": config["workflow"]["algorithm"],
               "capacity_status": report["capacity"]["status"],
               "completed_rounds": summary["completed_rounds"], "total_s": summary["total_ns"] / 1e9,
               **{f"{role}_total_s": duration / 1e9 for role, duration in phase_totals.items()},
               "completed_requests": whole["completed_requests"], "input_tokens": whole["input_tokens"],
               "output_tokens": whole["output_tokens"], "whole_run_requests_per_s": whole["requests_per_s"],
               "whole_run_output_tokens_per_s": whole["output_tokens_per_s"],
               "generation_requests_per_s": generated["requests_per_s"],
               "generation_output_tokens_per_s": generated["output_tokens_per_s"]}
    for name in ("latency", "ttft", "tpot"):
        for statistic in ("mean", "p95"):
            value = report["requests"][name][f"{statistic}_ns"]
            metrics[f"request_{name}_{statistic}_s"] = value / 1e9 if value is not None else None
    for kind in ("gpu", "cpu"):
        peaks = [amount for device, amount in storage["peak_bytes"].items() if device.startswith(f"{kind}:")]
        metrics[f"peak_{kind}_pool_gib"] = max(peaks) / 2**30 if peaks else None
    for name in ("capacity_blocks", "peak_used_blocks", "preemptions", "recompute_tokens"):
        metrics[f"kv_{name}"] = kv.get(name)
    if "cost_basis" in config:
        report["cost_basis"] = config["cost_basis"]
        metrics["cost_mode"] = ("measured_reference_with_engineering_estimates"
            if config["cost_basis"]["estimated_families"]
            else "measured_reference")
    if "inference" in reward:
        inference = reward["inference"]
        scored = inference["requests"]
        totals = {stage: sum(row["end_ns"] - row["start_ns"] for row in reward["records"] if row["stage"] == stage)
                  for stage in ("wake", "classify", "sleep")}
        copies = sum(row.get("transfer_bytes", 0) for row in reward["records"])
        report["reward_model"] = {
            "model": config["model"]["reward_model_name"], "frozen": True,
            "requests": len(scored), "input_tokens": sum(row["input_tokens"] for row in scored),
            "latency": _distribution([row["latency_ns"] for row in scored]),
            "subphase_ns": totals, "weight_transfer_bytes": copies,
            "weight_bytes_per_rank": inference["memory"]["instances"][0]["weight_bytes"],
            "scope": reward["scope"] + " Subphases are already included in score_total_s; scoring requests are excluded from policy throughput."}
        report["work"]["reward"] = _inference_work(directory, inference, "reward")
        report.setdefault("communication", {})["reward"] = inference["communication"]
        metrics.update(reward_model_requests=len(scored), reward_input_tokens=report["reward_model"]["input_tokens"],
                       reward_inference_s=totals["classify"] / 1e9, reward_weight_transfer_bytes=copies)
    if generation.get("media_input"):
        media = generation["media_input"]
        report["media_input"] = media
        metrics["media_input_total_s"] = sum(row["end_ns"] - row["start_ns"] for row in media["records"]) / 1e9
    if generation.get('planning'):
        planning = generation['planning']
        records = planning['records']
        totals = {kind: sum(row['end_ns']-row['start_ns'] for row in records if row['kind']==kind)
                  for kind in ('policy_generate','policy_input','world_predict','pixel_processor')}
        calls = [call for row in records if row['kind']=='world_predict' for call in row['calls']]
        report['planning'] = {
            'world_model': planning['world_model'], 'world_model_ranks': planning['world_model_ranks'],
            'static_bytes_per_replica': planning['static_bytes_per_replica'],
            'world_batches': len(calls), 'world_requests': sum(call['batch'] for call in calls),
            'predicted_frames': sum(call['batch']*call['predicted_frames'] for call in calls),
            'subphase_ns': totals,
            'execution': planning.get('world_execution'),
            'reference': planning.get('world_reference'),
            'world_operator_count': sum(call.get('operator_count', 0) for call in calls),
            'operator_memory_traffic_estimate_bytes': sum(call.get('device_memory_bytes', 0) for call in calls),
            'scope': planning['scope'] + ' Policy input is included in policy_generate. All subphases are already in generate_total_s; do not add them again.'}
        metrics.update(world_model_total_s=totals['world_predict']/1e9,
            pixel_processor_total_s=totals['pixel_processor']/1e9,
            policy_generation_total_s=totals['policy_generate']/1e9,
            world_model_requests=report['planning']['world_requests'],
            world_model_predicted_frames=report['planning']['predicted_frames'])
        report['work']['scope'] += ' Native DAG work also includes the fixed world-model and pixel-transfer phases.'
    report["timing"]["rounds"] = [{
        "round_id": row["round_id"], "completed": row["completed"], "duration_s": row["duration_ns"] / 1e9,
        "phase_s": {p["role"]: p["duration_ns"] / 1e9 for p in row["phases"]},
        "peak_storage_gib": {device: value / 2**30 for device, value in row["peak_used_bytes"].items()},
        "output_tokens": row["throughput"]["output_tokens"],
        "output_tokens_per_s": row["throughput"]["output_tokens_per_s"],
        "generation_output_tokens_per_s": row["generation_throughput"]["output_tokens_per_s"],
    } for row in rounds.values()]
    return {"key_metrics": metrics, **report}


def write_report(directory, *, summary=None, config=None, events=None):
    directory = Path(directory)
    summary = json.loads((directory / "summary.json").read_text()) if summary is None else summary
    config = json.loads((directory / "config.json").read_text()) if config is None else config
    if events is None:
        with (directory / "events.jsonl").open() as stream:
            report = build_report(directory, summary, config, (json.loads(line) for line in stream))
    else:
        report = build_report(directory, summary, config, events)
    (directory / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report
