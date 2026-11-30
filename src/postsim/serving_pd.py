"""Request-level KV handoff on the existing generation event timeline."""
import math

from .errors import Unsupported


def kv_messages(source_ranks, destination_ranks, *, kv_heads, bytes_per_head):
    """Intersect contiguous KV-head shards; EP never duplicates attention KV."""
    if any(kv_heads % len(ranks) for ranks in (source_ranks, destination_ranks)):
        raise Unsupported("PD KV handoff requires TP to divide KV heads without replication")
    source_width, destination_width = kv_heads // len(source_ranks), kv_heads // len(destination_ranks)
    messages = []
    for i, source in enumerate(source_ranks):
        for j, destination in enumerate(destination_ranks):
            heads = min((i + 1) * source_width, (j + 1) * destination_width) - max(i * source_width, j * destination_width)
            if heads > 0:
                messages.append((source, destination, heads * bytes_per_head))
    return tuple(messages)


class RequestHandoffs:
    def __init__(self, inference):
        self.inference = inference
        self.pending = []
        self.records = []

    def enqueue(self, request, source, current, identifiers, inflight):
        inference = self.inference
        loads = {group: sum(inflight[i] for i in group) for group in inference.decode_groups}
        minimum = min(loads.values())
        group = inference.routing_rng.choice([g for g in loads if loads[g] == minimum])
        destination = min(group, key=lambda i: (inflight[i], i))
        scheduler = inference.schedulers[destination]
        if inference.vision:
            inference.vision[destination].register(request.id, identifiers[request.id].request.media)
        blocks = math.ceil((request.output - 1) / scheduler.kv.block_size)
        if blocks > scheduler.memory.npu_pool.num_blocks:
            raise Unsupported("A PD request cannot complete within the destination KV pool")
        inflight[source] -= 1
        inflight[destination] += 1
        record = {"command_id": inference.active_command_id,
                  "sample_id": identifiers[request.id].request.sample_id,
                  "prefill_instance": source, "decode_instance": destination,
                  "prefill_complete_ns": current, "context_tokens": request.num_computed_tokens,
                  "status": "waiting"}
        self.records.append(record)
        self.pending.append((request, source, destination, record))

    def start_ready(self, current):
        inference = self.inference
        remaining = []
        for request, source, destination, record in self.pending:
            receiver = inference.schedulers[destination]
            if not receiver.reserve_decode(request):
                remaining.append((request, source, destination, record))
                continue
            sender = inference.schedulers[source]
            heads = sender.memory.kv_head
            source_tp = len(inference.instance_ranks[source])
            blocks = math.ceil(request.num_computed_tokens / sender.kv.block_size)
            bytes_per_head = blocks * sender.memory.npu_pool.bytes_per_block * source_tp // heads
            messages = kv_messages(inference.instance_ranks[source], inference.instance_ranks[destination],
                                   kv_heads=heads, bytes_per_head=bytes_per_head)
            record.update(start_ns=current, wait_ns=current - record["prefill_complete_ns"],
                          messages=messages, bytes=sum(count for _, _, count in messages), status="in_flight")

            def complete(end, request=request, sender=sender, receiver=receiver, record=record):
                # The destination allocation already exists. Make its contents
                # ready before the scheduler may submit this request's decode.
                sender.release_prefill(request)
                receiver.complete_decode(request)
                record.update(end_ns=end, duration_ns=end - record["start_ns"], status="completed")

            inference.backend.transfer(messages, complete)
            for index in (source, destination):
                inference.peak_kv_used_blocks[index] = max(inference.peak_kv_used_blocks[index],
                    inference.schedulers[index].memory.npu_pool.used_blocks)
        self.pending = remaining

    def report(self):
        return {"granularity": "request", "first_output_token": "prefill",
                "network_model": "native analytical links without dynamic contention",
                "requests": self.records, "message_count": sum(len(r.get("messages", ())) for r in self.records),
                "bytes": sum(r.get("bytes", 0) for r in self.records),
                "transfer_activity_ns": sum(r.get("duration_ns", 0) for r in self.records),
                "capacity_wait_ns": sum(r.get("wait_ns", 0) for r in self.records),
                "scope": "Submitted bytes, completed transfer activity and admission wait; unfinished requests retain explicit status"}
