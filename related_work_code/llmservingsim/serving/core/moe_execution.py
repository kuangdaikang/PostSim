"""Native MoE component ordering and deployment-aware table selection."""
from pathlib import Path

from profiler.core.moe_deployment import MoeTarget
from .communication import dtype_bytes
from .config_builder import get_device
from .logger import get_logger
from .moe_components import MoeComponentTable, MoeCoverageError
from .power_model import total_ring_data

_warned = set()
_log = get_logger('MoeComponents')


def _warn(ctx, reason):
    key = (ctx.perf_db['root'], ctx.tp_size, ctx.ep_total, reason)
    if key not in _warned:
        _warned.add(key)
        _log.warning('Native MoE profile unavailable: %s. Falling back to the legacy '
                     'EP table; DP/backend matching is not verified and accuracy may degrade.', reason)


def _collective(kind, dims, size):
    suffix = ('@' + dims if isinstance(dims, str) else
              '' if dims is None else ':'+','.join(str(int(v)) for v in dims))
    return f'{kind}{suffix} {size}'


def emit_native_components(ctx, bctx, lines, power_acc, layer_num, batch_id, batch_tag):
    if ctx.cost_provider is not None:
        return _emit_external_components(ctx, bctx, lines, layer_num, batch_id, batch_tag)
    root = Path(ctx.perf_db['root'])/f'tp{ctx.tp_size}'
    available = ctx.perf_db.setdefault('native_moe_index_present', {})
    if ctx.tp_size not in available:
        available[ctx.tp_size] = (root/'moe_components.json').is_file()
    if not available[ctx.tp_size]:
        if ctx.dp_sum_total_len:
            _warn(ctx, 'no DP-aware native component table is installed')
        return False
    counts = ctx.dp_token_counts
    if not counts:
        if ctx.dp_sum_total_len:
            raise ValueError('Native DP+EP needs the complete padded DP token vector')
        _warn(ctx, 'DP=1 prepare/finalize is not profiled by this component contract')
        return False
    if (sum(counts) != ctx.dp_sum_total_len or min(counts) != ctx.dp_min_total_len
            or counts[ctx.dp_rank] != bctx.total_len):
        raise ValueError('MoE token vector differs from this DP wave or sub-batch')
    dp = len(counts)
    if ctx.local_ep != ctx.tp_size or ctx.ep_total != ctx.tp_size*dp:
        raise ValueError('Native MoE requires full TP*DP expert parallelism')
    entries = ctx.perf_db['architecture']['catalog'].get('moe') or {}
    if len(entries) != 1:
        raise ValueError('Native MoE needs one unambiguous catalog component binding')
    entry = next(iter(entries.values()))
    if ctx.tp_size > 1 and type(entry.get('sequence_parallel')) is not bool:
        raise ValueError('TP+DP MoE needs an audited sequence-parallel catalog flag')
    sp = bool(ctx.tp_size > 1 and entry.get('sequence_parallel'))
    if ctx.gate.routing_policy not in ('BALANCED', 'CUSTOM'):
        _warn(ctx, f'policy={ctx.gate.routing_policy} needs local-assignment coverage beyond the balanced surface')
        return False
    expected = dict(model=ctx.model, hardware=ctx.hardware, variant=ctx.perf_db['variant'],
                    global_experts=ctx.gate.E, global_top_k=ctx.gate.k,
                    hidden_dim=ctx.config['hidden_size'],
                    intermediate_size=(ctx.config.get('moe_intermediate_size')
                                       or ctx.config['intermediate_size']))
    cache = ctx.perf_db.setdefault('native_moe_components', {})
    tables, domains = [], []
    for rank in range(ctx.dp_rank*ctx.local_ep, (ctx.dp_rank+1)*ctx.local_ep):
        target = MoeTarget(ctx.tp_size, dp, ctx.ep_total, rank, sp)
        key = (ctx.tp_size, dp, rank, sp)
        if key not in cache:
            try:
                cache[key] = MoeComponentTable(root, target=vars(target), expected=expected)
            except MoeCoverageError:
                _warn(ctx, f'TP={ctx.tp_size}, DP={dp}, EP={ctx.ep_total}, rank={rank}')
                return False
        tables.append(cache[key])
        domains.append(target.token_domains(counts))
    domain = domains[0]
    if any(d != domain for d in domains):
        raise ValueError('Local TP ranks disagree on the modeled token domains')
    mode_value = getattr(bctx.batch, 'cudagraph_mode', 0)
    if mode_value not in (0,1,2):
        raise ValueError('Unknown model-forward execution mode')
    # The modular MoE custom op is a graph-safe opaque region in either
    # PIECEWISE or FULL mode; NONE uses the eager acquisition.
    mode = 'graph' if mode_value else 'eager'
    local, gathered = domain['gate_rows'], domain['expert_rows']
    h, k = expected['hidden_dim'], expected['global_top_k']
    weight_loc = get_device(ctx.placement, layer_num, 'moe', 'weights')
    parts = []
    payloads = None
    for table in tables:
        contract = table.contract
        if dtype_bytes(contract['input_dtype']) != ctx.fp:
            raise ValueError('Native MoE activation dtype differs from runtime')
        this_payloads = (h*ctx.fp, k*dtype_bytes(contract['topk_weights_dtype']),
                         k*dtype_bytes(contract['topk_ids_dtype']))
        if payloads is not None and this_payloads != payloads:
            raise ValueError('MoE ranks disagree on dispatch tensor dtypes')
        payloads = this_payloads
        local_e = contract['local_experts']
        pairs = (gathered*k*local_e+ctx.gate.E-1)//ctx.gate.E
        if ctx.gate.gate_curve is None:
            active = round(local_e*(1-((ctx.gate.E-k)/ctx.gate.E)**gathered))
        else:
            active = round(ctx.gate._measured_activated(gathered)*local_e/ctx.gate.E)
        active = min(local_e, pairs, max((pairs+gathered-1)//gathered, active))
        times = (table.local_ns('gate_routing', mode, local),
                 table.expert_ns(mode, gathered, active, pairs),
                 table.local_ns('finalize_copy', mode, local))
        gate_bytes = contract.get('gate_weight_bytes')
        expert_bytes = contract.get('expert_weight_bytes')
        if type(gate_bytes) is not int or type(expert_bytes) is not int:
            raise ValueError('Native MoE profile must record measured component weight sizes')
        parts.append((times, gate_bytes, expert_bytes))
    group_size = ctx.ep_total if sp else dp
    if sp or ctx.tp_size == 1:
        dispatch_dims = ctx.ep_dim
    else:
        if ctx.ep_dim is None or ctx.tp_dim is None or len(ctx.ep_dim) != len(ctx.tp_dim):
            raise ValueError('Non-SP DP communication needs explicit topology dimensions')
        dispatch_dims = [e and not t for e,t in zip(ctx.ep_dim,ctx.tp_dim)]
        if not any(dispatch_dims):
            raise ValueError('DP collective has no network dimension')
    chunks = domain['dispatch_rows']
    # Retain the existing analytical ragged Ring envelope. This is an
    # equivalent network payload, not a claim that NCCL packs the tensors.
    remote_rows = gathered-min(chunks)
    dispatch_sizes = [(remote_rows*b+group_size-2)//(group_size-1) for b in payloads]
    combine_size = ((remote_rows*h*ctx.fp+group_size-2)//(group_size-1))*group_size
    dispatch = ' '.join(_collective('ALLGATHER',dispatch_dims,size) for size in dispatch_sizes)
    combine = _collective('REDUCESCATTER',dispatch_dims,combine_size)
    restore = 'NONE 0'
    if ctx.tp_size > 1:
        restore = _collective('ALLGATHER' if sp else 'ALLREDUCE',ctx.tp_dim,local*h*ctx.fp)

    # Three rank-local phases keep each rank's cost, with collectives
    # between phases. The final expert marker also preserves PP boundaries.
    for phase, name, end in ((0,'moe_gate_routing',dispatch),
                             (1,'moe_experts',combine),
                             (2,'moe_finalize_copy',restore)):
        for local_rank, (times, gate_bytes, expert_bytes) in enumerate(parts):
            lines.append((f'EXPERT {local_rank} NONE 0',))
            rows = gathered if phase == 1 else local
            weights = gate_bytes if phase == 0 else expert_bytes if phase == 1 else 0
            lines.append((name,str(times[phase]),'LOCAL',str(rows*h*ctx.fp),weight_loc,
                          str(weights),'LOCAL',str(rows*h*ctx.fp),'NONE','0',batch_tag))
        lines.append((f'EXPERT END {end}',))
    if power_acc is not None:
        power_acc.npu_latencies_ns.append(max(sum(p[0]) for p in parts))
        if weight_loc != 'LOCAL':
            power_acc.dram_weight_bytes += sum(g+e for _,g,e in parts)
        power_acc.link_data_bytes += sum(total_ring_data(s,group_size,collective='allgather') for s in dispatch_sizes)
        power_acc.link_data_bytes += total_ring_data(combine_size,group_size,collective='reducescatter')
        if ctx.tp_size > 1:
            power_acc.link_data_bytes += total_ring_data(local*h*ctx.fp,ctx.tp_size,
                collective='allgather' if sp else 'allreduce')
    return True


def _emit_external_components(ctx, bctx, lines, layer_num, batch_id, batch_tag):
    """Expose the native BF16 modular phases to a portable cost provider.

    Uses the same MoeTarget token domains and ragged Ring envelope as the
    measured component path. Individual operator costs are aggregated only
    between existing communication boundaries.
    """
    counts = ctx.dp_token_counts or (bctx.total_len,)
    dp = len(counts)
    ep = ctx.ep_total > 1
    if ((ep and (ctx.local_ep != ctx.tp_size or ctx.ep_total != ctx.tp_size * dp))
            or ctx.gate.E % ctx.ep_total or ctx.gate.routing_policy != 'BALANCED'):
        raise ValueError('Portable MoE requires balanced routing and either TP or full TP*DP EP')
    if counts[ctx.dp_rank] != bctx.total_len:
        raise ValueError('MoE token vector differs from this DP member')
    sp = ep and ctx.tp_size > 1 and dp > 1
    domain = (MoeTarget(ctx.tp_size, dp, ctx.ep_total, ctx.dp_rank * ctx.local_ep,
                       sp).token_domains(counts) if ep else dict(
        gate_rows=counts[ctx.dp_rank], expert_rows=sum(counts), dispatch_rows=counts))
    local, gathered = domain['gate_rows'], domain['expert_rows']
    h, e, k = ctx.config['hidden_size'], ctx.gate.E, ctx.gate.k
    local_e = e // ctx.ep_total
    expert_tp = 1 if ep else ctx.tp_size
    intermediate = ctx.config['moe_intermediate_size'] // expert_tp
    routed = ctx.gate.route_ep(layer_num, batch_id, gathered, ctx.ep_total)
    weight_loc = get_device(ctx.placement, layer_num, 'moe', 'weights')
    parts = []
    for local_rank in range(ctx.tp_size):
        rank = ctx.dp_rank * ctx.local_ep + local_rank if ep else 0
        pairs, extra = divmod(gathered * k, ctx.ep_total)
        pairs += rank < extra
        active = min(local_e, pairs, max((pairs + gathered - 1) // gathered,
                                        routed.activated_experts[rank]))
        rows, extra = divmod(pairs, active) if active else (0, 0)
        expert_counts = tuple(rows + (index < extra) if index < active else 0
                              for index in range(local_e))
        times = ctx.cost_provider.moe_components(ctx.config, gate_tokens=local,
            gathered_tokens=gathered, expert_counts=expert_counts,
            intermediate=intermediate, batch=bctx)
        if dp == 1:
            # The no-DP finalizer copies the local result before the outer TP
            # reduction. Keep it inside the existing expert submission slot.
            times = times[0], times[1] + times[2], 0
        parts.append(times)

    dispatch, combine, restore = 'NONE 0', 'NONE 0', 'NONE 0'
    if dp > 1:
        group_size = ctx.ep_total if sp else dp
        dispatch_dims = ctx.ep_dim if ep else [
            i == 1 for i in range(len(ctx.tp_dim))]
        remote_rows = gathered - min(domain['dispatch_rows'])
        # FusedTopK returns FP32 weights and INT32 ids in the BF16 Triton path.
        payloads = (h * ctx.fp, k * 4, k * 4)
        chunks = [(remote_rows * b + group_size - 2) // (group_size - 1) for b in payloads]
        dispatch = ' '.join(_collective('ALLGATHER', dispatch_dims, size) for size in chunks)
        combine_size = ((remote_rows * h * ctx.fp + group_size - 2) // (group_size - 1)) * group_size
        combine = _collective('REDUCESCATTER', dispatch_dims, combine_size)
        if ctx.tp_size > 1:
            restore = _collective('ALLGATHER' if sp else 'ALLREDUCE', ctx.tp_dim, local * h * ctx.fp)
    elif ctx.tp_size > 1:
        combine = _collective('ALLREDUCE', ctx.tp_dim, local * h * ctx.fp)
    phases = [(0, 'moe_gate_routing', dispatch), (1, 'moe_experts', combine)]
    if dp > 1:
        phases.append((2, 'moe_finalize_copy', restore))
    for phase, name, end in phases:
        for rank, times in enumerate(parts):
            lines.append((f'EXPERT {rank} NONE 0',))
            rows = gathered if phase == 1 else local
            weights = h * e * ctx.fp if phase == 0 else (
                local_e * 3 * h * intermediate * ctx.fp if phase == 1 else 0)
            lines.append((name, str(times[phase]), 'LOCAL', str(rows * h * ctx.fp), weight_loc,
                          str(weights), 'LOCAL', str(rows * h * ctx.fp), 'NONE', '0', batch_tag))
        lines.append((f'EXPERT END {end}',))
    return True
