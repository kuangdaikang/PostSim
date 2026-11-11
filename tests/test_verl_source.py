"""Optional real-verl CPU contracts; no downloaded checkpoint or GPU execution."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from fixtures import ROOT, prepared_task, publication_source
from postsim.backends.fsdp2 import VerlFSDP2Source
from postsim.errors import BackendFailure
from postsim.training import FSDP2OperatorWorkload
from postsim.publication import Qwen3TPWeightLayout, publication_cost_keys
from postsim.training_state import Qwen3ActivationBudget


class VerlSourceTests(unittest.TestCase):
    @unittest.skipUnless(os.getenv("POSTSIM_VERL_PYTHON"), "Requires the actual verl CPU environment")
    def test_vlm_reward_preserves_media_in_native_classification_chat(self):
        code = r'''
import asyncio, base64, json
from types import SimpleNamespace
import numpy as np
import torch
from PIL import Image
from omegaconf import OmegaConf
from verl.protocol import DataProto
from verl.experimental.reward_loop.reward_loop import RewardLoopWorker, _classification_media_payload
from vllm.entrypoints.pooling.classify.protocol import ClassificationChatRequest
from vllm.multimodal.media.image import ImageMediaIO
from vllm.multimodal.media.video import VideoMediaIO

async def check():
    image = Image.new('RGB',(8,8),color=(12,24,36))
    chat = [{'role':'user','content':[
        {'type':'image','image':image,'min_pixels':64,'max_pixels':64},
        {'type':'video','video':[image,image],'resized_height':8,'resized_width':8}]}]
    raw = np.empty(1,dtype=object); raw[0]=chat
    data = DataProto.from_dict(tensors={'responses':torch.tensor([[3,4]]),
        'attention_mask':torch.ones(1,4,dtype=torch.int64)},non_tensors={'raw_prompt':raw})
    worker = RewardLoopWorker.__new__(RewardLoopWorker)
    worker.config = OmegaConf.create({'reward':{'reward_model':{
        'model_path':'Qwen/reward','rollout':{'name':'vllm'}}}})
    worker.input_tokenizer = SimpleNamespace(decode=lambda ids:'action<eos>',eos_token='<eos>')
    worker.reward_model_processor = SimpleNamespace(image_processor=SimpleNamespace(patch_size=2))
    captured={}
    async def request(payload, endpoint):
        assert endpoint=='classify'
        captured.update(payload)
        ClassificationChatRequest.model_validate(payload)
        return {'data':[{'probs':[0.25]}]}
    worker._post_request=request
    result=await worker.compute_score_disrm(data)
    assert result=={'reward_score':0.25} and 'input' not in captured
    assert captured['messages'][-1]=={'role':'assistant','content':'action'}
    image_part,video_part=captured['messages'][0]['content']
    assert image_part['type']=='image_url' and video_part['type']=='video_url'
    url=video_part['video_url']['url']; mime,encoded=url.split(';base64,',1)
    frames,metadata=VideoMediaIO(ImageMediaIO(),**captured['media_io_kwargs']['video']).load_base64(mime[5:],encoded)
    assert frames.shape==(2,8,8,3) and metadata['fps']==2.0
    assert metadata['total_num_frames']==2 and metadata['do_sample_frames'] is False
    json.dumps(captured)
    remote=await _classification_media_payload([{'role':'user','content':[
        {'type':'video','video':'https://example.com/clip.mp4'}]}],2)
    assert remote['messages'][0]['content'][0]['video_url']['url']=='https://example.com/clip.mp4'
    assert 'media_io_kwargs' not in remote
    other={'role':'user','content':[{'type':'video','video':[image,image],
        'sample_fps':1,'resized_height':8,'resized_width':8}]}
    try:
        await _classification_media_payload([chat[0],other],2)
    except ValueError as error:
        assert 'timing metadata' in str(error)
    else:
        raise AssertionError('Conflicting per-video timing was silently lost')
asyncio.run(check())
assert not torch.cuda.is_initialized()
'''
        env = os.environ | {"CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                            "PYTHONPATH": str(ROOT / "related_work_code/verl")}
        result = subprocess.run([os.environ["POSTSIM_VERL_PYTHON"], "-c", code],
                                env=env, capture_output=True, text=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    @unittest.skipUnless(os.getenv("POSTSIM_VERL_PYTHON"), "Requires the actual verl CPU environment")
    def test_reward_model_uses_native_pooling_config_without_training_layout(self):
        task = prepared_task()
        del task["training"]
        task["reward_model_name"] = "Qwen/scalar-reward"
        task["reward_model_config"] = dict(task["model_config"])
        task["verl"] = json.loads((ROOT / "configs/models/qwen3_8b_grpo.json").read_text())["verl"]
        task["verl"].update({"reward.reward_model.enable": True,
            "reward.reward_model.rollout.name": "vllm",
            "reward.reward_model.rollout.enable_prefix_caching": False,
            "reward.reward_model.rollout.gpu_memory_utilization": 0.17,
            "actor_rollout_ref.rollout.n": 2,
            "actor_rollout_ref.actor.ppo_mini_batch_size": 2})
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "prepared"
            try:
                source = VerlFSDP2Source(ROOT / "related_work_code/verl",
                    Path(os.environ["POSTSIM_VERL_PYTHON"])).generate_task(task, 2, output)
            except BackendFailure as error:
                self.fail(f"{error}\n{(output / 'source.log').read_text()}")
            reward = source["controller"]["reward_model"]
            self.assertEqual(reward["model_config"]["num_labels"], 1)
            self.assertEqual(reward["rollout"]["tensor_model_parallel_size"], 2)
            self.assertEqual(reward["rollout"]["gpu_memory_utilization"], 0.17)
            self.assertEqual(reward["rollout"]["engine_kwargs"]["vllm"]["runner"], "pooling")
            self.assertNotIn("steps", reward)

    @unittest.skipUnless(os.getenv("POSTSIM_VERL_PYTHON"), "Requires the actual verl CPU environment")
    def test_vlm_value_loader_frozen_frontend_and_language_gradients(self):
        script = r'''
import tempfile, torch
from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration
from verl.utils.model import load_valuehead_model
from verl.workers.engine.fsdp.utils import freeze_vision_tower
from verl.models.transformers.monkey_patch import apply_monkey_patch
torch.set_num_threads(1)
config=Qwen3VLConfig(
    image_token_id=29, video_token_id=30, vision_start_token_id=28, vision_end_token_id=31,
    text_config=dict(hidden_size=32,intermediate_size=64,num_hidden_layers=3,num_attention_heads=2,
        num_key_value_heads=1,head_dim=16,vocab_size=32,max_position_embeddings=128,bos_token_id=1,eos_token_id=2,
        rope_scaling=dict(mrope_interleaved=True,mrope_section=[4,2,2],rope_type="default")),
    vision_config=dict(depth=3,hidden_size=32,intermediate_size=64,num_heads=4,patch_size=2,
        temporal_patch_size=2,spatial_merge_size=2,out_hidden_size=32,num_position_embeddings=16,
        deepstack_visual_indexes=[0,1,2]))
config._attn_implementation="eager"
with tempfile.TemporaryDirectory() as directory:
    actor=Qwen3VLForConditionalGeneration(config)
    actor.save_pretrained(directory)
    config.num_labels=1
    critic=load_valuehead_model(directory,torch.float32,config,False,attn_implementation="eager")
    assert not hasattr(critic,"lm_head")
    assert torch.equal(critic.model.visual.patch_embed.proj.weight,actor.model.visual.patch_embed.proj.weight)
    freeze_vision_tower(critic)
    apply_monkey_patch(critic,use_remove_padding=True,ulysses_sp_size=1,use_fused_kernels=False)
    for modality, token in (("image",29),("video",30)):
        critic.zero_grad(set_to_none=True)
        ids=torch.tensor([[1,28,token,token,token,token,31,2,3]])
        pixels=torch.randn(16,24)
        extra=({"pixel_values":pixels,"image_grid_thw":torch.tensor([[1,4,4]])} if modality=="image" else
               {"pixel_values_videos":pixels,"video_grid_thw":torch.tensor([[1,4,4]])})
        output=critic(input_ids=ids,attention_mask=None,
            position_ids=torch.arange(9).view(1,1,9).expand(4,1,9),use_cache=False,**extra)
        assert output.logits.shape==(1,9,1)
        output.logits[:,-2:].square().sum().backward()
        assert critic.score.weight.grad.abs().sum()>0
        assert critic.model.language_model.layers[0].self_attn.q_proj.weight.grad is not None
        assert all(p.grad is None and not p.requires_grad for p in critic.model.visual.parameters())
assert not torch.cuda.is_initialized()
'''
        env = os.environ | {"CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                            "PYTHONPATH": str(ROOT / "related_work_code/verl")}
        result = subprocess.run([os.environ["POSTSIM_VERL_PYTHON"], "-c", script],
                                env=env, capture_output=True, text=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stderr)

    @unittest.skipUnless(os.getenv("POSTSIM_VERL_PYTHON"), "Requires the actual verl CPU environment")
    def test_dynamic_budget_and_dp_count_use_actual_verl(self):
        samples = [{"sample_id": str(i), "group_id": str(i // 2), "prompt_tokens": 5,
                    "output_tokens": 95 if i < 6 else 5} for i in range(12)]
        request = {"ranks": 2, "balance_batch": True, "component": "actor", "critic_warmup": 0,
                   "rounds": [{"samples": samples, "epochs": [[[str(i) for i in range(12)]]]}],
                   "inference": {role: {"use_dynamic_bsz": True, "max_tokens": budget,
                                         "micro_batch_size": None}
                                 for role, budget in (("old_log_prob", 160), ("reference", 320))}}
        actor = {"use_dynamic_bsz": True, "ppo_max_token_len_per_gpu": 160,
                 "ppo_micro_batch_size_per_gpu": None,
                 "fsdp_config": {"use_no_sync_for_gradient_accumulation": False}}
        script = """
import json, sys, torch
from pathlib import Path
from postsim.backends._verl_fsdp2 import rank_batches
root = Path(sys.argv[1])
request, actor = json.loads((root / 'input.json').read_text())
torch.multiprocessing.start_processes(rank_batches, args=(root, request, actor),
                                     nprocs=2, join=True, start_method='fork')
assert not torch.cuda.is_initialized()
"""
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            (output / "input.json").write_text(json.dumps([request, actor]))
            env = os.environ | {"CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1",
                                "OPENBLAS_NUM_THREADS": "1", "GLOO_SOCKET_IFNAME": "lo",
                                "PYTHONPATH": os.pathsep.join((str(ROOT / "src"),
                                                               str(ROOT / "related_work_code/verl")))}
            result = subprocess.run([os.environ["POSTSIM_VERL_PYTHON"], "-c", script, str(output)],
                                    env=env, capture_output=True, text=True, timeout=120)
            self.assertEqual(result.returncode, 0, result.stderr)
            ranks = [json.loads((output / f"rank{rank}.json").read_text()) for rank in range(2)]
        for rank in ranks:
            step = rank["steps"][0]
            self.assertEqual(len(step["micro_batches"]), 6)
            self.assertTrue(all(batch["tokens"] <= 160 for batch in step["micro_batches"]))
            self.assertEqual(sorted(s for batch in step["micro_batches"] for s in batch["sample_ids"]),
                             sorted(step["sample_ids"]))
        for index, (role, budget) in enumerate((("old_log_prob", 160), ("reference", 320))):
            forwards = [rank["forwards"][index] for rank in ranks]
            self.assertEqual(len(forwards[0]["micro_batches"]), len(forwards[1]["micro_batches"]))
            for forward in forwards:
                self.assertEqual(forward["role"], role)
                self.assertEqual(forward["sample_ids"], sorted(forward["sample_ids"], key=int))
                self.assertTrue(all(batch["tokens"] <= budget for batch in forward["micro_batches"]))
                self.assertEqual(sum(batch["tokens"] for batch in forward["micro_batches"]), 330)

    @unittest.skipUnless(os.getenv("POSTSIM_VERL_PYTHON"), "Requires the actual verl/Transformers CPU environment")
    def test_short_task_and_meta_shapes_without_checkpoint_or_cuda(self):
        root = Path(__file__).resolve().parents[1]
        cases = [
            dict(model_type="qwen3", hidden_size=16, intermediate_size=48, num_hidden_layers=2,
                 num_attention_heads=4, num_key_value_heads=2, head_dim=8, vocab_size=64),
            dict(model_type="llama", hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                 num_attention_heads=4, num_key_value_heads=2, vocab_size=64),
            dict(model_type="llama", hidden_size=32, intermediate_size=80, num_hidden_layers=2,
                 num_attention_heads=4, num_key_value_heads=2, vocab_size=128),
        ]
        script = """
import json, sys, torch
from pathlib import Path
from postsim.backends._verl_fsdp2 import inspect_model
root = Path(sys.argv[1])
runtime = {"actor_rollout_ref": {"actor": {"fsdp_config": {"wrap_policy": {}}}}}
results = [inspect_model(root / str(i), runtime, 2) for i in range(3)]
try:
    inspect_model(root / 'tied', runtime, 2)
except ValueError as error:
    assert 'Tied embeddings' in str(error)
else:
    raise AssertionError('Tied embeddings were silently accepted')
assert not torch.cuda.is_initialized()
(root / 'result.json').write_text(json.dumps(results))
"""
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            for name, case in [(str(i), c) for i, c in enumerate(cases)] + [
                    ("tied", cases[1] | {"tie_word_embeddings": True})]:
                model_dir = output / name
                model_dir.mkdir()
                (model_dir / "config.json").write_text(json.dumps(
                    {"tie_word_embeddings": False, "attention_bias": False, "attention_dropout": 0,
                     "hidden_act": "silu", "use_sliding_window": False, **case}))
            env = os.environ | {"CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1",
                                "PYTHONPATH": os.pathsep.join((str(root / "src"),
                                                               str(root / "related_work_code/verl")))}
            result = subprocess.run([os.environ["POSTSIM_VERL_PYTHON"], "-c", script, str(output)],
                                    env=env, capture_output=True, text=True, timeout=120)
            self.assertEqual(result.returncode, 0, result.stderr)
            models = json.loads((output / "result.json").read_text())
            task = prepared_task()
            del task["training"]
            task["model_config"].update(cases[0])
            task["verl"] = json.loads((ROOT / "configs/models/qwen3_8b_grpo.json").read_text())["verl"]
            task["verl"]["actor_rollout_ref.rollout.n"] = 2
            task["verl"]["actor_rollout_ref.actor.ppo_mini_batch_size"] = 2
            task["verl"]["actor_rollout_ref.actor.optim.override_optimizer_config"] = {"foreach": False}
            prepared = output / "prepared"
            try:
                source = VerlFSDP2Source(ROOT / "related_work_code/verl",
                    Path(os.environ["POSTSIM_VERL_PYTHON"])).generate_task(task, 2, prepared)
            except BackendFailure as error:
                self.fail(f"{error}\n{(prepared / 'source.log').read_text()}")
            self.assertEqual(source["model"], models[0])
            self.assertEqual(source["publication"]["tensor_parallel_size"], 2)
            self.assertEqual(source["settings"]["temperature"], task["sampling"]["temperature"])
            self.assertFalse(source["settings"]["optimizer_foreach"])
            self.assertEqual(len(source["steps"]), 1)
            for rank, entry in enumerate(source["steps"][0]["ranks"]):
                self.assertEqual(entry["sample_ids"], [f"r{rank}m0", f"r{rank}m1"])
                self.assertEqual([batch["tokens"] for batch in entry["micro_batches"]], [8, 12])
            self.assertEqual([forward["role"] for forward in source["forwards"]],
                             ["old_log_prob", "reference"])
            self.assertEqual(json.loads((prepared / "workload.json").read_text()), source)
        for case, model in zip(cases, models):
            with self.subTest(case=case["model_type"], hidden=case["hidden_size"]):
                self.assertEqual(model["model_type"], case["model_type"])
                self.assertEqual(model["qk_norm"], case["model_type"] == "qwen3")
                self.assertEqual(model["head_dim"], case.get("head_dim", case["hidden_size"] // 4))
                h, i, d, layers, vocab = (model[k] for k in (
                    "hidden_size", "intermediate_size", "head_dim", "layers", "vocab_size"))
                expected = 2*vocab*h + h + layers*(2*h + 2*h*d*(4+2) + 3*h*i +
                                                   (2*d if model["qk_norm"] else 0))
                self.assertEqual(model["parameters"], expected)
                self.assertEqual(len(model["units"]), layers + 3)
                source = publication_source()
                source["model"] = model
                tasks = FSDP2OperatorWorkload(source).tasks(0)
                query = next(t for t in tasks if t.task_id.endswith("micro0/layer0/forward/q_proj"))
                self.assertEqual(query.shape, (8, 4*d, h))
                self.assertTrue(Qwen3ActivationBudget(source).states(tasks, training=True))
                self.assertGreater(Qwen3TPWeightLayout(source, 2).weight_bytes, 0)
                self.assertTrue(publication_cost_keys(source))


    @unittest.skipUnless(os.getenv("POSTSIM_VERL_PYTHON"), "Requires the actual verl CPU environment")
    def test_ppo_critic_meta_and_engine_batching_on_four_virtual_ranks(self):
        task = prepared_task()
        del task["training"]
        task["critic_model_config"] = dict(task["model_config"])
        task["verl"] = json.loads((ROOT / "configs/models/qwen3_8b_ppo.json").read_text())["verl"]
        task["verl"].update({"actor_rollout_ref.actor.ppo_mini_batch_size": 4,
                             "critic.ppo_mini_batch_size": 4, "critic.ppo_epochs": 2,
                             "trainer.critic_warmup": 2})
        with tempfile.TemporaryDirectory() as temporary:
            prepared = Path(temporary) / "prepared"
            try:
                source = VerlFSDP2Source(ROOT / "related_work_code/verl",
                    Path(os.environ["POSTSIM_VERL_PYTHON"])).generate_task(task, 4, prepared)
            except BackendFailure as error:
                self.fail(f"{error}\n{(prepared / 'source.log').read_text()}")
            self.assertEqual(source["algorithm"], "ppo")
            self.assertEqual(source["controller"]["critic_warmup"], 2)
            self.assertEqual(source["steps"], [])
            self.assertEqual({forward["role"] for forward in source["forwards"]}, {"old_log_prob", "reference"})
            critic = source["critic"]
            self.assertEqual(critic["model"]["head"],
                dict(kind="value", name="score", unit="root", out_features=1, bias=True))
            root = next(u for u in critic["model"]["units"] if u["name"] == "root")
            self.assertEqual(root["local_numel"], [21,4,4,4])
            self.assertEqual(root["shard_numel"], 21)
            self.assertEqual(len(critic["steps"]), 2)
            self.assertEqual([entry["role"] for entry in critic["forwards"]], ["values"])
            for stage in (critic["steps"][0], critic["forwards"][0]):
                self.assertTrue(all(len(rank["micro_batches"]) == 1 for rank in stage["ranks"]))
            tasks = FSDP2OperatorWorkload(critic).tasks(0)
            self.assertEqual({t.shape for t in tasks if t.kernel == "value_loss"}, {(1,4),(1,8)})
            self.assertEqual({t.shape for t in tasks if t.kernel == "fsdp_gather_copy_out" and t.unit == "root"}, {(84,3)})
