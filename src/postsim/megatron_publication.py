"""Naive Megatron-Bridge export and colocated vLLM weight publication.

Bridge conversion units gather within training TP/EP, never across dense DP.
The IPC path packs individual HF tensors into bounded BF16 buckets and loads
each destination parameter separately.
"""
import math

from .contracts import ExecutionPlan, NodeState, Operation
from .errors import CoverageMissing, StateConflict, Unsupported
from .megatron_state import MegatronStorageLayout
from .publication import TransitionCosts
from .serving_deployment import publication_target


def _units(source):
    model, p = source['model'], source['parallel']
    local_experts = model['experts'] // p['ep'] if model['experts'] else 0
    for unit in model['export_units']:
        if unit['expert'] is not None and unit['expert'] >= local_experts:
            continue
        outputs = []
        if unit['expert'] is None:
            outputs = [dict(o, expert=None) for o in unit['outputs']]
        else:
            for ep_index in range(p['ep']):
                expert = ep_index * local_experts + unit['expert']
                outputs.extend(dict(o, name=o['name'].replace(f".experts.{unit['expert']}.", f".experts.{expert}."),
                    expert=expert) for o in unit['outputs'])
        yield dict(unit, outputs=outputs, full_numel=sum(math.prod(o['shape']) for o in outputs))


def _load_numel(source, output, rank, *, storage=False):
    target, model = publication_target(source, rank), source['model']
    tp, ep = target['tp'], target['ep']
    shape = list(output['shape'])
    if output['expert'] is not None and ep > 1:
        local = model['experts'] // ep
        if output['expert'] // local != target['expert_rank']:
            return 0
        return math.prod(shape)
    if storage and (output['name'].endswith('.embed_tokens.weight') or output['name'] == 'lm_head.weight'):
        shape[0] = math.ceil(shape[0] / 64) * 64
    if output['tp_axis'] is not None:
        if shape[output['tp_axis']] % tp:
            raise Unsupported('Publication target dimensions must divide rollout TP')
        shape[output['tp_axis']] //= tp
    return math.prod(shape)


def megatron_publication_cost_keys(source):
    keys = set()
    bucket = source['publication']['bucket_bytes']
    for unit in _units(source):
        for output in unit['outputs']:
            count = math.prod(output['shape'])
            if count * 2 <= bucket:
                keys.add(('tensor_copy', 'bf16', (count,), ()))
            for rank in range(source['ranks']):
                load = _load_numel(source, output, rank)
                if load:
                    keys.add(('tensor_copy', 'bf16', (load,), ()))
    return tuple(sorted(keys))


class MegatronPublicationModel:
    def __init__(self, source, costs, cost_provenance, *, residency, transition_costs=None, operator_submit_ns=0):
        self.source, self.costs, self.cost_provenance = source, costs, cost_provenance
        self.residency = residency
        self.transitions = transition_costs or TransitionCosts()
        self.submit_ns = operator_submit_ns
        self.layout = MegatronStorageLayout(source)
        self.bucket_bytes = source['publication']['bucket_bytes']
        publication = source['publication']
        if (publication['backend'] != 'naive' or not publication['free_cache_engine']
                or publication['dtype'] != 'bfloat16'):
            raise Unsupported('Megatron publication supports resident BF16 naive IPC with cache sleep')
        if source['model']['experts'] and any(source['model']['experts'] % publication_target(source, rank)['ep']
                                             for rank in range(source['ranks'])):
            raise Unsupported('Rollout experts must divide the expert parallel group')
        # Independent shape calculation checks that the publication destination
        # matches the actual serving weight allocation on every physical rank.
        for rank in range(source['ranks']):
            count = sum(_load_numel(source, output, rank, storage=True) for unit in _units(source) for output in unit['outputs'])
            if count * 2 != residency.weight_bytes_by_rank[rank]:
                raise StateConflict(f'Megatron publication and serving weights differ on rank {rank}: {count * 2} vs {residency.weight_bytes_by_rank[rank]}')

    def prepare(self, command, outcomes, samples):
        if command.role != 'publish':
            raise StateConflict('Megatron publication requires publish command')
        operations = []
        for rank in range(self.source['ranks']):
            operations.extend(self._rank(command, rank))
        return (ExecutionPlan(command, tuple(operations), (), (), (), self.cost_provenance),)

    def _rank(self, command, rank):
        p, publication = self.source['parallel'], self.source['publication']
        prefix = f'{command.command_id}/r{rank}'
        device = f'gpu:{rank}'
        ops, tail, sequence = [], None, 0
        groupmap = p['by_rank'][str(rank)]
        leader = publication_target(self.source, rank)['engine_leader']
        def host(label, cost, state=None):
            nonlocal tail
            identity = prefix + '/' + label
            ops.append(Operation(identity, 'host', rank, cost, (tail,) if tail else (), state=state))
            tail = identity
            return identity
        def compute(label, count, state=None):
            nonlocal tail
            if not count:
                return tail
            key = ('tensor_copy','bf16',(count,),())
            try:
                duration = self.costs[key]
            except KeyError as exc:
                raise CoverageMissing(f'Missing Megatron publication cost {key}') from exc
            identity = prefix + '/' + label
            ops.append(Operation(identity,'compute',rank,duration,(tail,) if tail else (),state=state))
            tail=identity
            return identity
        def gather(label, count, kind, state):
            nonlocal tail
            group=groupmap[kind]
            identity=prefix+'/'+label
            ops.append(Operation(identity,'all_gather',rank,0,(tail,) if tail else (),
                communication_bytes=count,communication_group=group,state=state))
            tail=identity
            return identity
        durations=self.transitions.durations
        host('actor_cache_release',durations['actor_cache_release'])
        host('wake_weights',durations['wake_weights'],self.residency.wake_state(rank, prefix + "/wake_weights", weights=True))
        if leader:
            host('start_receiver_rpc',durations['publication_ipc_dispatch'])
        bucket=prefix+':bucket'
        host('allocate_bucket',durations['publication_bucket_prepare'],NodeState(
            memory=((bucket,device,self.bucket_bytes),),completed_bindings=((bucket,bucket),)))
        pending_bytes,pending=0,[]
        def flush():
            nonlocal pending_bytes,pending,sequence
            if not pending_bytes:
                return
            host(f'ipc_dispatch{sequence}',durations['publication_ipc_dispatch'])
            weight=self.residency.weight_views[rank]
            for index,count in pending:
                if count:
                    host(f'load_submit{index}',self.submit_ns)
                    compute(f'load{index}',count,NodeState(read_views=(bucket,),write_views=(weight,)))
            sequence+=1
            pending_bytes,pending=0,[]
        for index,unit in enumerate(_units(self.source)):
            count=unit['full_numel']
            host(f'export_submit{index}',self.submit_ns)
            view=None
            if unit['tp_sharded'] and p['tp']>1:
                view=prefix+f':tp_export{index}'
                gather(f'tp_export{index}',unit['local_numel']*2,'tp',NodeState(
                    memory=((view,device,unit['numel']*2),),completed_bindings=((view,view),)))
            if unit['expert'] is not None and p['ep']>1:
                old=view
                view=prefix+f':ep_export{index}'
                gather(f'ep_export{index}',unit['numel']*2,'ep',NodeState(
                    memory=((view,device,count*2),),completed_bindings=((view,view),),
                    write_views=(old,) if old else (),released_views=(old,) if old else ()))
            read=(view,) if view else self.layout.parameter_views(rank)
            for output_index,output in enumerate(unit['outputs']):
                identity=f'{index}_{output_index}'
                count=math.prod(output['shape'])
                if pending_bytes and pending_bytes+count*2>self.bucket_bytes:
                    flush()
                load=_load_numel(self.source,output,rank)
                if count*2>self.bucket_bytes:
                    # Oversized tensors alias their gathered/source storage;
                    # CUDA IPC does not pack them into another allocation.
                    host(f'ipc_direct{identity}',durations['publication_ipc_dispatch'])
                    if load:
                        host(f'load_submit{identity}',self.submit_ns)
                        compute(f'load_direct{identity}',load,NodeState(
                            read_views=read,write_views=(self.residency.weight_views[rank],)))
                else:
                    host(f'pack_submit{identity}',self.submit_ns)
                    compute(f'pack{identity}',count,NodeState(read_views=read,write_views=(bucket,)))
                    pending_bytes+=count*2
                    pending.append((identity,load))
            if view:
                # Conversion outputs have been consumed or copied into the
                # bucket; their common gather buffer can now be returned.
                host(f'release_export{index}',0,NodeState(write_views=(view,),released_views=(view,)))
        if pending_bytes:
            flush()
        else:
            host('final_empty_dispatch',durations['publication_ipc_dispatch'])
        host('release_bucket',durations['publication_cleanup'],NodeState(write_views=(bucket,),released_views=(bucket,)))
        if leader:
            host('receiver_done_rpc',durations['publication_ipc_dispatch'])
            host('set_global_steps_rpc',durations['publication_ipc_dispatch'])
        barrier=prefix+'/barrier'
        ops.append(Operation(barrier,'all_reduce',rank,0,(tail,),communication_bytes=4))
        tail=barrier
        host('wake_kv',durations['wake_kv'],self.residency.wake_state(rank, prefix + "/wake_kv", kv=True))
        return ops
