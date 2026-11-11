"""Fixed policy/action -> iVideoGPT -> CPU pixels -> policy execution.

Only work and dependencies are simulated. World operators include native
LLMServingSim AR traces and use the common execution interface.
"""
from dataclasses import replace
import math

from .contracts import Command, Completion, ExecutionPlan, NodeState, Operation
from .errors import StateConflict
from .execution import execute_plan


class PlanningGeneration:
    def __init__(self, generation, workload, world_model, hardware, settings, vision_config, submit_ns):
        self.generation, self.workload, self.world_model = generation, workload, world_model
        self.backend = generation.backend
        self.ranks = tuple(settings['world_model_ranks'])
        self.paths = hardware['transfer_paths']
        self.cpu_bw = hardware['cpu']['memory_bandwidth_bytes_per_s']
        self.vision, self.submit_ns = vision_config, submit_ns
        self.storage = None
        self.cpu_views, self.records = {}, []
        self.round_peak_bytes = {}
        self.round_id, self.step_id = None, None
        self.model = world_model.layout
        self.static_bytes = self.model['static_bytes']
        self.generation.media_inputs.source_view = self.media_source
        for entry in workload.rounds:
            if not entry.planning:
                raise ValueError('Every planning round needs explicit action steps')
            samples = {s.sample_id:s for s in entry.samples}
            for step in entry.planning:
                for call in step.world_calls:
                    if call.replica >= len(self.ranks):
                        raise ValueError('World call replica exceeds the configured world-model pool')
                    for consumer in call.consumers:
                        media = next(m for m in samples[consumer.sample_id].media if m.media_id == consumer.media_id)
                        frames = consumer.consumed_frames(call.predicted_frames)
                        expected = math.ceil(frames / vision_config['temporal_patch_size'])
                        if media.grid_thw[0] != expected or (media.kind == 'image' and frames != 1):
                            raise ValueError('Consumer media must describe its selected frame window with native temporal padding')

    def initial_allocations(self):
        return [dict(id=f'world_weights:r{rank}', device=f'gpu:{rank}', bytes=self.static_bytes,
                     views=[f'world_weights:r{rank}']) for rank in self.ranks]

    def attach_storage(self, storage):
        self.storage = storage
        self.generation.attach_storage(storage)

    def prepare(self, command, outcomes, samples):
        if command.role != 'generate' or tuple(o.request.sample_id for o in outcomes) != command.sample_ids:
            raise StateConflict('Planning actions must match the complete round workload')
        return (ExecutionPlan(command, (), (), (), (), 'Fixed per-action planning; native world and policy execution'),)

    def _media_bytes(self, media):
        # Native processor returns FP32 flattened temporal/spatial patches.
        return math.prod(media.grid_thw) * self.vision['in_channels'] * self.vision['temporal_patch_size'] * self.vision['patch_size']**2 * 4

    def _input_view(self, sample_id, media_id):
        return f'planning:r{self.round_id}:{sample_id}:{media_id}'

    def _allocate_cpu(self, key, size):
        self.storage.allocate(key, 'cpu:0', size)
        self.storage.bind(key, key)
        self.cpu_views[key] = size

    def _release(self, view):
        allocation = self.storage.views[view]
        self.storage.unbind(view)
        self.storage.release(allocation)

    def release_round(self, round_id):
        if round_id != self.round_id:
            raise StateConflict('Planning input lifetime does not match published round')
        for view in tuple(self.cpu_views):
            self._release(view)
        self.cpu_views.clear()

    def _run(self, name, operations):
        command = Command(name, 'world_predict', self.round_id, (), 0, component='world_model')
        plan = ExecutionPlan(command, tuple(operations), (), (), (),
            'World architecture and shared operator costs; native serving trace, explicit host transfers')
        return execute_plan(self.backend, self.storage, plan,
                            lambda event, state: self._observe_storage())

    def _observe_storage(self):
        peak = self.round_peak_bytes.setdefault(self.round_id, {})
        for device in self.storage.capacities:
            peak[device] = max(peak.get(device, 0), self.storage.used(device))

    def media_source(self, request, media):
        view = self._input_view(request.sample_id, media.media_id)
        if view not in self.cpu_views:
            raise StateConflict(f'Policy media is not ready: {view}')
        return view

    def _world(self, calls, samples):
        if not calls:
            return
        ops, tails, outputs, call_records = [], {}, [], []
        for index, call in enumerate(calls):
            rank=self.ranks[call.replica]
            prefix=f'round{self.round_id}.step{self.step_id}.world{index}'
            operations, cpu_output, cost, download = self.world_model.call(prefix, rank,
                len(call.action_sample_ids), call.predicted_frames,
                transfer_path=tuple(self.paths[str(rank)]),
                depends_on=(tails[rank],) if rank in tails else ())
            ops.extend(operations)
            tails[rank]=download
            outputs.append((cpu_output,cost,call))
            call_records.append(dict(call=index, replica=call.replica, rank=rank, **cost))
        start=self.backend.now_ns
        self._run(f'round{self.round_id}.step{self.step_id}.world',ops)
        self.records.append(dict(round_id=self.round_id,step=self.step_id,kind='world_predict',start_ns=start,
                                 end_ns=self.backend.now_ns,calls=call_records))
        bindings, memory, raw, moved = [], [], [], 0
        for cpu_output,cost,call in outputs:
            raw.append(cpu_output)
            for consumer in call.consumers:
                media=next(m for m in samples[consumer.sample_id].media if m.media_id==consumer.media_id)
                size=self._media_bytes(media)
                view=self._input_view(consumer.sample_id,consumer.media_id)
                memory.append((view,'cpu:0',size)); bindings.append((view,view))
                self.cpu_views[view]=size
                # Read BF16 decoded pixels, then conversion/resize/normalize/patch output.
                frames = consumer.consumed_frames(call.predicted_frames)
                moved += (cost['output_bytes']//len(call.action_sample_ids)
                          * frames // call.predicted_frames + 3*size)
        duration=self.submit_ns + math.ceil(moved/self.cpu_bw*1e9)
        name=f'round{self.round_id}.step{self.step_id}.processor'
        start=self.backend.now_ns
        self._run(name,[Operation(name,'host',self.generation.ranks[0],duration,state=NodeState(
            memory=tuple(memory),write_views=tuple(raw),released_views=tuple(raw),completed_bindings=tuple(bindings)))])
        self.records.append(dict(round_id=self.round_id,step=self.step_id,kind='pixel_processor',start_ns=start,
            end_ns=self.backend.now_ns,modeled_memory_bytes=moved,output_bytes=sum(v[2] for v in memory)))

    def execute(self, plan, outcomes):
        if self.cpu_views:
            raise StateConflict('Previous planning inputs must be released after its update/publication')
        start=self.backend.now_ns
        self.round_id=plan.command.round_id
        self._observe_storage()
        entry=self.workload.rounds[self.round_id]
        samples={s.sample_id:s for s in entry.samples}
        produced={(c.sample_id,c.media_id) for step in entry.planning for call in step.world_calls for c in call.consumers}
        for sample in entry.samples:
            for media in sample.media:
                if (sample.sample_id,media.media_id) not in produced:
                    self._allocate_cpu(self._input_view(sample.sample_id,media.media_id),self._media_bytes(media))
        by_id={o.request.sample_id:o for o in outcomes}
        for index,step in enumerate(entry.planning):
            self.step_id=index
            command=replace(plan.command,command_id=f'{plan.command.command_id}.action{index}',sample_ids=step.sample_ids)
            selected=tuple(by_id[s] for s in step.sample_ids)
            inner=self.generation.prepare(command,selected,{})[0]
            admission=self.storage.admit(inner.execution_id,inner.memory,inner.read_views,inner.write_views,
                inner.completed_bindings,inner.required_devices)
            completed=False
            before=self.backend.now_ns
            try:
                self.generation.execute(inner,selected)
                completed=True
            finally:
                self.storage.finish(admission,completed=completed)
            self.records.append(dict(round_id=self.round_id,step=index,kind='policy_generate',start_ns=before,
                                     end_ns=self.backend.now_ns,sample_ids=list(step.sample_ids)))
            self._world(step.world_calls,samples)
        return Completion(plan.execution_id,start,self.backend.now_ns,
                          tuple((r,self.backend.now_ns) for r in self.backend.capabilities.ranks))

    def report(self):
        result=self.generation.report()
        inputs = [dict(round_id=row['round_id'],kind='policy_input',start_ns=row['start_ns'],
                       end_ns=row['end_ns'],transfer_bytes=row['transfer_bytes'])
                  for row in self.generation.media_inputs.records]
        result['planning']={'world_model':self.world_model.config['checkpoint'],'world_model_ranks':self.ranks,
            'static_bytes_per_replica':self.static_bytes,'records':self.records+inputs,
            'round_peak_bytes':self.round_peak_bytes,
            'world_execution':'Native LLMServingSim Llama operator traces plus video codec operators; common native compute/host/copy execution, no call-level timing table',
            'world_reference':'Official no_grad call with FP32 resident parameters, FP32 hidden/residual and BF16 autocast; LLMServingSim reference fused/attention kernels, not identical historical HF kernels',
            'scope':'One action per training sample; fixed batches/dependencies; no functional prediction, filtering, or role pipeline. World KV resets at each frame; codec tensors and parameter casts follow operator lifetimes. GPU BF16 policy inputs use a conservative stage lifetime; processed CPU media persist through updates. CPU preprocessing uses one submission plus (decoded bytes + 3 x processed FP32 bytes)/CPU bandwidth.'}
        return result
