"""Scalar pooling retains native prefill scheduling, without decode or logits."""
from contextlib import contextmanager
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

from fixtures import ASTRA, SERVING, prepared_task
from postsim.backends.astra import NativeAstraBackend
from postsim.cost_database import CostDatabase


@contextmanager
def pooling_model():
    with tempfile.TemporaryDirectory() as temporary:
        directory = Path(temporary)
        name = f"postsim-pooling/{directory.name}"
        config = prepared_task()["model_config"] | dict(max_position_embeddings=128,
            torch_dtype="bfloat16", postsim_task="classify", num_labels=1)
        model = directory / "models" / f"{name}.json"
        model.parent.mkdir(parents=True)
        model.write_text(json.dumps(config))
        previous = os.environ.get("LLMSERVINGSIM_MODEL_CONFIG_ROOT")
        os.environ["LLMSERVINGSIM_MODEL_CONFIG_ROOT"] = str(directory / "models")
        sys.path.insert(0, str(SERVING))
        try:
            yield directory, name, config
        finally:
            sys.path.pop(0)
            if previous is None:
                os.environ.pop("LLMSERVINGSIM_MODEL_CONFIG_ROOT", None)
            else:
                os.environ["LLMSERVINGSIM_MODEL_CONFIG_ROOT"] = previous


class PoolingTests(unittest.TestCase):
    @unittest.skipUnless(ASTRA.is_file() and importlib.util.find_spec("chakra"), "Requires native serving ASTRA")
    def test_last_chunk_executes_scalar_head_once_and_releases_native_kv(self):
        with pooling_model() as (directory, name, config):
            from serving.core.scheduler import Scheduler
            from serving.core.trace_generator import generate_trace
            from serving.core.graph_generator import generate_graph
            from serving.core.memory_model import calculate_sizes
            from serving.core.utils import get_workload

            scheduler = Scheduler(name, 0, 0, 4, 6, 2, 2, 1, 1, 4, 0, None, 16, 16, 0,
                False, False, None, None, enable_chunked_prefill=True,
                npu_memory_utilization=.5, async_scheduling=False)
            scheduler.add_request([0, name, 8, 8, 0, 0])
            scheduler.add_request([1, name, 10, 10, 0, 0])
            # Classification replaces the vocab head with one replicated FP32 head.
            lm_head_bytes = calculate_sizes(name, "lm_head", 1, parallel=2)[1]
            self.assertEqual(calculate_sizes(name, "score_head", 1, parallel=2)[1], 4 * config["hidden_size"])
            old_task = scheduler.memory.config["postsim_task"]
            scheduler.memory.config = scheduler.memory.config | {"postsim_task": "generate"}
            self.assertEqual(scheduler.memory.get_weight() - scheduler.memory.weight,
                             lm_head_bytes - 4 * config["hidden_size"])
            scheduler.memory.config = scheduler.memory.config | {"postsim_task": old_task}
            calls, completed_ids, generated_tokens, prompt_tokens = [], [], 0, 0
            class Layers:
                def __call__(self, layer, model, tp, batch):
                    calls.append((batch.batch.batch_id, layer, batch.lm_head_len))
                    return 100
            native = NativeAstraBackend(SERVING, directory / "backend", ranks=2)
            try:
                current = 0
                for iteration in range(3):
                    batch = scheduler.schedule(current, 0)
                    self.assertIsNotNone(batch)
                    for rank in (1,):
                        self.assertIs(scheduler.schedule(current, rank, batch.batch_id), batch)
                    trace = generate_trace(batch, "A100", 2, 1, 1, 1, max_num_batched_tokens=6,
                        placement={"default": {"weights": "LOCAL", "kv_loc": "LOCAL", "kv_evict_loc": "LOCAL"},
                                   "block": [], "layer": {}},
                        inputs_root=str(directory / "inputs"), cost_provider=Layers())
                    names = [row[0] for row in trace.rows]
                    self.assertNotIn("lm_head", names)
                    self.assertNotIn("sampler", names)
                    self.assertFalse(any(str(row[8]).startswith("ALLGATHER") for row in trace.rows))
                    self.assertIn("final_layernorm", names)
                    expected = () if iteration == 0 else (iteration - 1,)
                    self.assertEqual(batch.pooling_request_ids, expected)
                    if expected:
                        self.assertEqual(names[-3:], ["last_token_pool", "pool_cast", "score_head"])
                        self.assertEqual(trace.rows[-1][7], "4")
                    else:
                        self.assertNotIn("score_head", names)
                        self.assertEqual(trace.rows[-1][7], "0")
                    generate_graph(batch, "A100", 2, inputs_root=str(directory / "inputs"), trace=trace)
                    prefix = Path(get_workload(batch, "A100", inputs_root=str(directory / "inputs")))
                    finish = native.execute_graph(f"score{iteration}", prefix).end_ns
                    for rank in (0, 1):
                        prompt, generated, completed = scheduler.add_done(batch.batch_id + 1, rank, finish)
                        prompt_tokens += prompt
                        generated_tokens += generated
                        completed_ids.extend(request.id for request in completed)
                    current = finish
                self.assertEqual(completed_ids, [0, 1])
                self.assertEqual((prompt_tokens, generated_tokens), (18, 0))
                self.assertTrue(scheduler.is_request_empty())
                self.assertEqual(scheduler.memory.npu_pool.used_blocks, 0)
                self.assertTrue(all(request.ttft is None and request.tpot is None for request in scheduler.done))
                self.assertEqual([count for _, layer, count in calls if layer == "score_head"], [1, 1])
            finally:
                native.close()

    def test_scalar_costs_share_the_database_and_have_no_sampling_charge(self):
        from types import SimpleNamespace
        root = Path(__file__).resolve().parents[1]
        database = CostDatabase.from_path(root / "profiles/estimated/cost_database.json",
            target_hardware=root / "profiles/hardware/h200_nvl.json")
        model = json.loads((root / "configs/models/architectures/qwen3_8b.json").read_text())
        model.update(postsim_task="classify", num_labels=1)
        provider = database.serving(sampling=database.serving_settings["baseline_sampling"])
        batch = SimpleNamespace(batch=SimpleNamespace(cudagraph_mode=0), total_len=64, lm_head_len=2)
        for layer in ("last_token_pool", "pool_cast", "score_head"):
            self.assertGreater(provider(layer, model, 2, batch), 0)
        self.assertIn(("last_token_pool", "bf16", (2, model["hidden_size"]), ()), provider.lookups)
        self.assertIn(("gemm_nt", "fp32", (2, 1, model["hidden_size"]), ()), provider.lookups)
        self.assertFalse(any("sampler" in key[0] or "lm_head" in key[0] for key in provider.lookups))
