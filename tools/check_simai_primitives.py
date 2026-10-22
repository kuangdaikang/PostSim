#!/usr/bin/env python3
"""Check AICB CPU generation and one compute/collective binding, not a training simulator."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SERVING = ROOT.parent / 'related_work_code/llmservingsim'
AICB = ROOT.parent / 'related_work_code/simai/aicb'
ASTRA = SERVING / 'astra-sim'
TAIL_NS = (1000, 1500)  # Explicit probe operations, not optimizer costs.


def cpu_env() -> dict[str, str]:
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               MKL_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
    return env


def generate(length: int, output: Path) -> dict:
    output.mkdir()
    env = cpu_env()
    env['PYTHONPATH'] = str(AICB)
    command = ['nice', '-n', '10', sys.executable, '-m',
               'workload_generator.SimAI_training_workload_generator',
               '--frame', 'Megatron', '--world_size', '2',
               '--tensor_model_parallel_size', '2', '--pipeline_model_parallel', '1',
               '--global_batch', '1', '--micro_batch', '1', '--num_layers', '1',
               '--hidden_size', '128', '--num_attention_heads', '4', '--vocab_size', '128',
               '--model_name', 'cpu_adapter_fixture', '--gpu_type', 'CPU_FIXTURE',
               '--seq_length', str(length)]
    result = subprocess.run(command, cwd=output, env=env, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=30)
    (output / 'generator.log').write_text(result.stdout)
    if result.returncode:
        raise RuntimeError(f'AICB failed; see {output / "generator.log"}')
    paths = list((output / 'results/workload').glob('*.txt'))
    if len(paths) != 1:
        raise ValueError(f'Expected one generated workload: {paths}')
    path = paths[0]
    lines = path.read_text().splitlines()
    if len(lines) < 3 or int(lines[1]) != len(lines) - 2:
        raise ValueError('Workload row count mismatch')
    tokens = lines[0].split()
    expected = {'model_parallel_NPU_group:': '2', 'ep:': '1', 'pp:': '1',
                'vpp:': '1', 'ga:': '1', 'all_gpus:': '2', 'pp_comm:': '0',
                'checkpoints:': '0', 'checkpoint_initiates:': '0'}
    if tokens[0] != 'HYBRID_TRANSFORMER_FWD_IN_BCKWD':
        raise ValueError('Unexpected workload policy')
    for key, value in expected.items():
        if tokens.count(key) != 1 or tokens[tokens.index(key) + 1] != value:
            raise ValueError(f'This probe only supports the tiny fixed fixture: {key}')
    rows = [line.split() for line in lines[2:]]
    if any(len(row) != 12 for row in rows):
        raise ValueError('Expected the pinned 12-column Work_Item format')
    selected = [(index + 3, row) for index, row in enumerate(rows)
                if row[0] == 'attention_layer']
    if len(selected) != 1:
        raise ValueError('Expected one attention row in the one-layer fixture')
    line, row = selected[0]
    if row[1] != '-1' or row[3] != 'ALLREDUCE':
        raise ValueError('Unexpected primitive fields')
    compute, size = int(row[2]), int(row[4])
    if compute != 1 or size != 2 * length * 128:
        raise ValueError('Unexpected fixed compute cost or TP communication size')
    return {'sequence_length': length, 'command': command, 'path': str(path),
            'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'header': lines[0], 'rows': len(rows), 'selected_line': line,
            'selected_fields': row, 'compute_placeholder_ns': compute,
            'forward_allreduce_bytes': size}


def write_graph(prefix: Path, source: dict, communication: bool) -> None:
    from chakra.schema.protobuf.et_def_pb2 import ALL_REDUCE, COMM_COLL_NODE, COMP_NODE, GlobalMetadata, Node
    from chakra.src.third_party.utils.protolib import encodeMessage

    for rank in range(2):
        node = Node(id=1, name='AICB_attention_forward_placeholder', type=COMP_NODE,
                    duration_micros=source['compute_placeholder_ns'])
        node.attr.add(name='is_cpu_op', bool_val=False)
        node.attr.add(name='num_ops', int64_val=0)
        nodes = [node]
        if communication:
            comm = Node(id=2, name='AICB_attention_forward_ALLREDUCE',
                        type=COMM_COLL_NODE, data_deps=[1])
            comm.attr.add(name='is_cpu_op', bool_val=False)
            comm.attr.add(name='comm_type', int64_val=ALL_REDUCE)
            comm.attr.add(name='comm_size', int64_val=source['forward_allreduce_bytes'])
            comm.attr.add(name='comm_priority', int32_val=0)
            comm.attr.add(name='involved_dim').bool_list.values.append(True)
            nodes.append(comm)
        tail = Node(id=3, name=f'probe_tail_rank{rank}', type=COMP_NODE,
                    duration_micros=TAIL_NS[rank], data_deps=[2 if communication else 1])
        tail.attr.add(name='is_cpu_op', bool_val=False)
        tail.attr.add(name='num_ops', int64_val=0)
        nodes.append(tail)
        with Path(f'{prefix}.{rank}.et').open('wb') as stream:
            encodeMessage(stream, GlobalMetadata(version='0.0.4'))
            for item in nodes:
                encodeMessage(stream, item)


def probe(prefix: Path, configs: Path, output: Path) -> dict:
    sys.path.insert(0, str(SERVING))
    from serving.core.controller import Controller
    binary = ASTRA / 'build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Unaware'
    if not binary.is_file():
        raise FileNotFoundError(binary)
    command = ['nice', '-n', '10', str(binary), '--start-npu-ids=0', '--end-npu-ids=1',
               f'--workload-configuration={prefix}',
               f'--system-configuration={configs / "system/system.json"}',
               f'--network-configuration={output / "network.yml"}',
               f'--memory-configuration={configs / "memory/memory_expansion.json"}']
    process = subprocess.Popen(command, cwd=ASTRA, env=cpu_env(), text=True,
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, bufsize=1)
    lines: queue.Queue[str | None] = queue.Queue()
    transcript: list[str] = []

    def read() -> None:
        try:
            for line in process.stdout:
                transcript.append(line)
                lines.put(line)
        finally:
            lines.put(None)

    thread = threading.Thread(target=read, daemon=True)
    thread.start()
    controller = Controller(2)
    reports = {}
    last = None
    deadline = time.monotonic() + 20
    try:
        while len(reports) < 2:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError('Two-rank primitive timed out')
            try:
                line = lines.get(timeout=remaining)
            except queue.Empty as exc:
                raise TimeoutError('Two-rank primitive timed out') from exc
            if line is None:
                raise RuntimeError('Backend exited before reporting both ranks')
            parsed = controller.parse_output(line)
            if parsed is not None:
                last = parsed
            if 'Waiting' in line:
                if last is None or last['sys'] not in (0, 1) or last['id'] != 0:
                    raise AssertionError(('Unexpected completion', last))
                if last['sys'] in reports:
                    raise AssertionError('Repeated rank completion')
                reports[last['sys']] = last
                # Each rank has its own handshake. Do not equate one with a group barrier.
                process.stdin.write(('exit' if len(reports) == 2 else 'done') + '\n')
                process.stdin.flush()
                last = None
        process.stdin.close()
        returncode = process.wait(timeout=5)
        if returncode:
            raise RuntimeError(f'Backend exit status {returncode}')
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=2)
        thread.join(timeout=2)
        Path(f'{prefix}.log').write_text(''.join(transcript))
    return {'command': command, 'per_rank': [reports[rank] for rank in range(2)]}


def check(configs: Path, output: Path) -> dict:
    for name in ('system/system.json', 'memory/memory_expansion.json'):
        if not (configs / name).is_file():
            raise FileNotFoundError(configs / name)
    output.mkdir(parents=True, exist_ok=False)
    (output / 'network.yml').write_text(
        'topology: [FullyConnected]\nnpus_count: [2]\nbandwidth: [16.0]\nlatency: [20000.0]\n')
    sources = [generate(length, output / f'seq{length}') for length in (16, 32)]
    probes = {}
    for name, source, communication in [('without_collective', sources[0], False),
                                       ('seq16_collective', sources[0], True),
                                       ('seq32_collective', sources[1], True)]:
        prefix = output / name
        write_graph(prefix, source, communication)
        probes[name] = probe(prefix, configs, output)
    for rank in range(2):
        baseline = probes['without_collective']['per_rank'][rank]['cycle']
        small = probes['seq16_collective']['per_rank'][rank]['cycle']
        large = probes['seq32_collective']['per_rank'][rank]['cycle']
        if baseline != 1 + TAIL_NS[rank] or not baseline < small < large:
            raise AssertionError((rank, baseline, small, large))
    result = {
        'scope': 'AICB CPU source generation and isolated forward compute/ALLREDUCE binding',
        'clock_owner': 'native LLMServingSim ASTRA fork; separate runs per probe',
        'duration_micros_unit_in_this_fork': 'ns',
        'sources': sources, 'probes': probes,
        'limitations': [
            'This is not a converter of the whole HYBRID training schedule.',
            'Header-driven pipeline, recomputation and IG/WG/optimizer semantics remain unconverted.',
            'Compute costs are fixed placeholders, not H200 profiles.',
            'Only one collective group and two virtual ranks are checked.',
            'Multi-rank dynamic phase barriers, memory lifetimes, weight publication and GRPO are not validated.',
        ],
    }
    (output / 'summary.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--configs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='Fresh directory for evidence')
    args = parser.parse_args()
    print(json.dumps(check(args.configs.resolve(), args.output.resolve()), indent=2))
