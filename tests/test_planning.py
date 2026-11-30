"""Native operator-level world planning dependencies and storage lifetimes."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fixtures import ASTRA, BINARY, ROOT, SERVING, inputs
from postsim.backends.astra import NativeAstraBackend
from postsim.backends.simai import SimAISimulation
from postsim.backends.simai_dag import SimAIDagBackend
from postsim.backends.synchronous import SynchronousBackends
from postsim.contracts import Command, Completion, ExecutionPlan, NodeState, Operation, Request
from postsim.cost_database import CostDatabase
from postsim.execution import execute_plan
from postsim.planning import PlanningGeneration
from postsim.state import StorageLedger
from postsim.serving_vision import MediaInputs
from postsim.workload import Workload
from postsim.world_inference import WorldModelInference


class NativePolicy:
    """A tiny native policy graph; LLMServingSim routing is tested separately."""
    ranks = (0, 1)
    view_prefix = 'rollout'
    disaggregated = False
    instance_ranks = {0: (0, 1)}

    def __init__(self, backend):
        self.backend = backend
        self.media_inputs = None
        self.vision_config = dict(temporal_patch_size=2, in_channels=3, patch_size=2)

    def attach_storage(self, storage):
        self.storage = storage

    def prepare(self, command, outcomes, samples):
        return (ExecutionPlan(command, (), (), (), (), "Native policy fixture"),)

    def execute(self, plan, outcomes):
        start = self.backend.now_ns
        self.media_inputs.prepare(plan.command, {0: outcomes})
        operations = []
        for rank in self.ranks:
            views = tuple(view for view, identity in self.storage.views.items()
                          if ':media:' in view and self.storage.allocations[identity].device == f"gpu:{rank}")
            if not views:
                raise AssertionError("Policy input upload must finish before native compute")
            operations.append(Operation(plan.execution_id + f"/r{rank}", "compute", rank, 1000,
                                        state=NodeState(read_views=views)))
        result = execute_plan(self.backend, self.storage,
            ExecutionPlan(plan.command, tuple(operations), (), (), (), "Native policy fixture"))
        self.media_inputs.finish()
        return Completion(plan.execution_id, start, result.end_ns, result.per_rank)


@unittest.skipUnless(BINARY.is_file() and ASTRA.is_file() and importlib.util.find_spec("chakra"),
                     "Requires native SimAI/ASTRA and Chakra")
class PlanningTests(unittest.TestCase):
    def test_pd_policy_reuses_world_and_processor_dependencies_across_steps(self):
        from test_frozen_vision import source_with_vision
        from test_generation_dp import SyntheticLayers
        from test_generation_pd import inference
        from test_generation_pd_vision import VisionCosts
        media = dict(media_id='video',kind='video',grid_thw=[1,2,2],token_spans=[[1,1]])
        samples = [dict(sample_id=f's{i}',group_id=f'g{i//2}',prompt_tokens=8,output_tokens=3,media=[media])
                   for i in range(4)]
        round_ = dict(samples=samples,training=dict(epochs=[[[s['sample_id'] for s in samples]]]),
            planning=[dict(sample_ids=['s0','s1'],world_calls=[dict(replica=0,
                action_sample_ids=['s0','s1'],predicted_frames=2,consumers=[
                    dict(request_index=i,sample_id=f's{i+2}',media_id='video') for i in range(2)])]),
                dict(sample_ids=['s2','s3'],world_calls=[])])
        work = Workload([round_,round_])
        hardware = dict(transfer_resources={'host':dict(bandwidth_bytes_per_s=1e9,latency_ns=5)},
            transfer_paths={str(r):['host'] for r in range(3)},cpu=dict(memory_bandwidth_bytes_per_s=1e9))
        with tempfile.TemporaryDirectory() as temporary:
            directory=Path(temporary)
            provider=SyntheticLayers(); provider.costs=VisionCosts()
            visual=source_with_vision()['model']['vision_config']
            policy=inference(directory,[('prefill',(0,),1,1),('decode',(1,),1,1)],
                vision_config=visual,cost_provider=provider)
            inputs(directory,ranks=3)
            native=SimAIDagBackend(SimAISimulation(BINARY),directory/'topology.txt',directory/'network.conf',
                directory/'training',transfer_resources=hardware['transfer_resources'])
            backend=SynchronousBackends(NativeAstraBackend(SERVING,directory/'backend',ranks=2,
                configs=policy.configs,groups=policy.communication_groups),training_backend=native)
            policy.backend=backend
            policy.media_inputs=MediaInputs(policy,provider.costs,hardware['transfer_paths'])
            database=CostDatabase.from_path(ROOT/'profiles/estimated/cost_database.json',
                target_hardware=ROOT/'profiles/hardware/h200_nvl.json')
            world=WorldModelInference(json.loads((ROOT/'configs/models/architectures/ivideogpt_bair_64_act_cond.json').read_text()),
                repository=SERVING,provider=database.serving(sampling=database.serving_settings['baseline_sampling']),
                output=directory/'world',submit_ns=10)
            planning=PlanningGeneration(policy,work,world,hardware,dict(world_model_ranks=[2]),visual,10)
            storage=StorageLedger({'cpu:0':2**20,'gpu:0':2**30,'gpu:1':2**30,'gpu:2':4*2**30})
            allocations=planning.initial_allocations()+[
                dict(id=view,device=f'gpu:{r}',bytes=size,views=[view]) for r in (0,1)
                for view,size in ((policy.weight_views[r],policy.weight_bytes_by_rank[r]),
                                  (policy.static_views[r],policy.static_buffer_bytes_by_rank[r]))]
            for allocation in allocations:
                storage.allocate(allocation['id'],allocation['device'],allocation['bytes'])
                for view in allocation['views']: storage.bind(view,allocation['id'])
            planning.attach_storage(storage)
            try:
                for round_id in range(2):
                    outcomes=tuple(work.resolve(Request(s['sample_id'],s['group_id'],round_id,8,round_id,
                        work.rounds[round_id].samples[i].media)) for i,s in enumerate(samples))
                    command=Command(f'round{round_id}.generate','generate',round_id,tuple(s['sample_id'] for s in samples),round_id)
                    plan,=planning.prepare(command,outcomes,{})
                    planning.execute(plan,outcomes)
                    rows=[r for r in planning.records if r['round_id']==round_id]
                    first,second=[r for r in rows if r['kind']=='policy_generate']
                    prediction=next(r for r in rows if r['kind']=='world_predict')
                    processor=next(r for r in rows if r['kind']=='pixel_processor')
                    self.assertGreaterEqual(prediction['start_ns'],first['end_ns'])
                    self.assertGreaterEqual(processor['start_ns'],prediction['end_ns'])
                    self.assertGreaterEqual(second['start_ns'],processor['end_ns'])
                    self.assertTrue(planning.cpu_views)
                    self.assertFalse(policy.media_inputs.pending)
                    self.assertTrue(all(not v.media and not v.cache for v in policy.vision.values()))
                    planning.release_round(round_id)
                    self.assertEqual(storage.used('cpu:0'),0)
                report=planning.report()
                self.assertEqual(report['generated_tokens'],24)
                self.assertEqual(len(report['kv_handoff']['requests']),8)
                self.assertEqual(report['planning']['world_model_ranks'],(2,))
                self.assertTrue(all(not b['vision']['new_media'] for b in report['batches'] if b['pd_stage']=='decode'))
            finally:
                backend.close()

    def test_replica_parallelism_input_dependencies_and_round_cleanup(self):
        media = dict(media_id="video", kind="video", grid_thw=[1, 2, 2], token_spans=[[1, 1]])
        samples = [dict(sample_id=f"s{i}", group_id=f"g{i // 2}", prompt_tokens=8,
                        output_tokens=2, media=[dict(media)]) for i in range(4)]
        calls = [dict(replica=replica, action_sample_ids=[f"s{index}"], predicted_frames=2,
                      consumers=[dict(request_index=0, sample_id=f"s{index + 2}", media_id="video")])
                 for index, replica in enumerate((0, 1))]
        calls.append(dict(replica=0, action_sample_ids=["s0"], predicted_frames=2, consumers=[]))
        work = Workload([dict(samples=samples, training={"epochs": [[[s["sample_id"] for s in samples]]]},
            planning=[dict(sample_ids=["s0", "s1"], world_calls=calls),
                      dict(sample_ids=["s2", "s3"], world_calls=[])])])
        hardware = dict(transfer_resources={f"pcie{r}": dict(bandwidth_bytes_per_s=1e9, latency_ns=5)
                                            for r in range(4)},
                        transfer_paths={str(r): [f"pcie{r}"] for r in range(4)},
                        cpu=dict(memory_bandwidth_bytes_per_s=1e9))
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            inputs(directory, ranks=4)
            native = SimAIDagBackend(SimAISimulation(BINARY), directory / "topology.txt", directory / "network.conf",
                directory / "training", transfer_resources=hardware["transfer_resources"],
                groups={"policy": (0, 1)}, group_strategies={"policy": "dp"})
            backend = SynchronousBackends(NativeAstraBackend(SERVING, directory / "serving", ranks=2),
                                          training_backend=native)
            try:
                policy = NativePolicy(backend)
                costs = {("gpu_cast_fp32_bf16", "fp32", (96, 1), ()): 10}
                policy.media_inputs = MediaInputs(policy,costs,hardware['transfer_paths'])
                database = CostDatabase.from_path(ROOT / "profiles/estimated/cost_database.json",
                    target_hardware=ROOT / "profiles/hardware/h200_nvl.json")
                world = WorldModelInference(
                    json.loads((ROOT / "configs/models/architectures/ivideogpt_bair_64_act_cond.json").read_text()),
                    repository=SERVING,
                    provider=database.serving(sampling=database.serving_settings["baseline_sampling"]),
                    output=directory / "world", submit_ns=10)
                planning = PlanningGeneration(policy, work, world,
                    hardware,
                    dict(world_model_ranks=[2, 3]),
                    dict(temporal_patch_size=2, in_channels=3, patch_size=2), 10)
                storage = StorageLedger({"cpu:0": 2**20, "gpu:0": 2**20, "gpu:1": 2**20,
                                         "gpu:2": 4 * 2**30, "gpu:3": 4 * 2**30})
                for allocation in planning.initial_allocations():
                    storage.allocate(allocation["id"], allocation["device"], allocation["bytes"])
                    for view in allocation["views"]:
                        storage.bind(view, allocation["id"])
                planning.attach_storage(storage)
                outcomes = tuple(work.resolve(Request(s.sample_id, s.group_id, 0, s.prompt_tokens, 0, s.media))
                                 for s in work.rounds[0].samples)
                command = Command("round0.generate", "generate", 0, tuple(s["sample_id"] for s in samples), 0)
                plan, = planning.prepare(command, outcomes, {})
                events, context_allocations, submitted_operations = [], {}, []
                original_execute = backend.execute

                def execute(plan, *, on_operation=None):
                    submitted_operations.extend(plan.operations)
                    def observe(event):
                        events.append(event)
                        if on_operation is not None:
                            on_operation(event)
                        if event.phase == 'start' and event.operation_id.endswith('/predict/action_projection'):
                            prefix = event.operation_id.split('/predict/', 1)[0]
                            self.assertIn(prefix + ':autocast/encoder.conv_in', storage.views)
                        if event.phase == 'start' and event.operation_id.endswith('/predict/frame1/action'):
                            prefix = event.operation_id.split('/predict/', 1)[0]
                            self.assertNotIn(prefix + ':predict/frame0/kv', storage.views)
                        if event.operation_id.endswith('/decode/context_token_ids'):
                            prefix = event.operation_id.removesuffix('/decode/context_token_ids')
                            if event.phase == 'start':
                                context_allocations[prefix] = storage.views[prefix + ':encode/context_token_ids']
                            else:
                                self.assertEqual(storage.views[prefix + ':decode/context_token_ids'],
                                                 context_allocations[prefix])
                                self.assertNotIn(prefix + ':encode/context_token_ids', storage.views)
                    return original_execute(plan, on_operation=observe)

                with patch.object(backend, "execute", side_effect=execute):
                    result = planning.execute(plan, outcomes)
                times = {(event.operation_id, event.phase): event.time_ns for event in events}
                first, parallel, serial = (f"round0.step0.world{i}" for i in range(3))
                parallel_encode = min(event.time_ns for event in events
                    if event.operation_id.startswith(parallel + "/encode/")
                    and not event.operation_id.endswith("/submit") and event.phase == "start")
                self.assertLess(parallel_encode, times[first + "/d2h", "complete"])
                self.assertGreaterEqual(times[serial + "/submit", "start"], times[first + "/d2h", "complete"])
                processor_end = times["round0.step0.processor", "complete"]
                later_uploads = [event for event in events if "round0.generate.action1:media:" in event.operation_id
                                 and event.operation_id.endswith("/h2d") and event.phase == "start"]
                self.assertEqual(len(later_uploads), 4)
                self.assertTrue(all(event.time_ns >= processor_end for event in later_uploads))
                records = planning.records
                duration = sum(row["end_ns"] - row["start_ns"] for row in records
                               if row["kind"] in ("policy_generate", "world_predict", "pixel_processor"))
                self.assertEqual(result.end_ns - result.start_ns, duration)
                self.assertEqual(len(planning.cpu_views), 4)
                self.assertEqual(storage.used("cpu:0"), 4 * 384)
                static = world.layout["static_bytes"]
                self.assertEqual([storage.used(f"gpu:{r}") for r in range(4)], [0, 0, static, static])
                self.assertGreater(planning.round_peak_bytes[0]["gpu:2"], static)
                self.assertGreater(planning.round_peak_bytes[0]["gpu:3"], static)
                for call in next(row["calls"] for row in records if row["kind"] == "world_predict"):
                    self.assertGreater(call["operator_count"], 100)
                    self.assertEqual(set(call["phase_gpu_service_ns"]), {"encode", "predict", "decode", "autocast"})
                    self.assertEqual(sum(call["phase_gpu_service_ns"].values()), call["gpu_service_ns"])
                    self.assertEqual(call["prefill_tokens_per_frame"], [257, 274])
                    self.assertEqual(call["cost_kind"], "operator_level")
                # A storage-only tensor view launches no GPU kernel. Its
                # dependency/alias event remains in the graph at zero service.
                view = first + "/decode/context_token_ids"
                self.assertEqual(times[view, "complete"], times[view, "start"])
                for prefix in (first, parallel, serial):
                    submitted = [op for op in submitted_operations
                                 if op.operation_id.startswith(prefix + "/")
                                 and op.operation_id.endswith("/submit")]
                    self.assertTrue(all(op.kind == "host" and op.duration_ns >= 10 for op in submitted))
                    norms = [op for op in submitted if op.operation_id.endswith("layernorm/submit")]
                    self.assertTrue(norms)
                    self.assertTrue(all(op.duration_ns == 6 * 10 for op in norms))
                    call = next(c for row in records if row["kind"] == "world_predict"
                                for c in row["calls"] if c["call"] == (first, parallel, serial).index(prefix))
                    self.assertEqual(call["host_service_ns"], sum(op.duration_ns for op in submitted))
                self.assertEqual(planning.round_peak_bytes[0]["cpu:0"], storage.peak_bytes["cpu:0"])
                self.assertGreaterEqual(policy.media_inputs.round_peak_bytes[0]['gpu:0'],384+192+24)
                self.assertFalse(policy.media_inputs.views)
                self.assertEqual(len(policy.media_inputs.records),2)
                self.assertTrue(all(row['transfer_bytes']==4*(384+24) for row in policy.media_inputs.records))
                planning.release_round(0)
                self.assertEqual(storage.used("cpu:0"), 0)
                self.assertEqual(set(storage.views), {"world_weights:r2", "world_weights:r3"})
            finally:
                backend.close()


if __name__ == "__main__":
    unittest.main()
