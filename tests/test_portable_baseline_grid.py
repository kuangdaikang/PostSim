import contextlib
import io
import json
import math
from pathlib import Path
import tempfile
import unittest

from postsim.experiments.portable_operator_costs import MULTI_TENSOR, baseline_grid, main, partition_source
from postsim.operator_work import operator_work


class PortableBaselineGridTests(unittest.TestCase):
    def test_grid_separates_size_and_tensor_count_with_bounded_storage(self):
        keys = baseline_grid()
        self.assertEqual(len(keys), len(set(keys)))
        for key in keys:
            self.assertGreater(operator_work(key).memory_bytes, 0)
            if key[0] not in (*MULTI_TENSOR, "fsdp_reduce_pack"):
                continue
            count, parameters = key[2][:2]
            alignment = key[2][2] if key[0] == "fsdp_reduce_pack" else 1
            source = partition_source(count, parameters, alignment)
            unit = source["model"]["units"][0]
            self.assertEqual(len(unit["tensors"]), parameters)
            self.assertEqual(sum(math.prod(t["shard_shape"]) for t in unit["tensors"]), count)
            self.assertTrue(all(math.prod(t["shape"]) % alignment == 0 for t in unit["tensors"]))
        adamw = [key for key in keys if key[0] == "adamw"]
        self.assertGreater(len({key[2][0] for key in adamw if key[2][1] == 128}), 2)
        self.assertGreater(len({key[2][1] for key in adamw if key[2][0] == 2**24}), 2)
        self.assertLessEqual(max(key[2][0] * 20 for key in adamw), 12 * 1024**3)

    def test_dry_run_does_not_require_a_model_or_output(self):
        output = io.StringIO()
        with tempfile.TemporaryDirectory() as temporary, contextlib.redirect_stdout(output):
            table = Path(temporary) / "empty.json"
            table.write_text(json.dumps({"hardware": "synthetic", "entries": []}))
            main(["--table", str(table), "--dry-run", "--kernels", "gpu_cast_fp32_bf16", "adamw"])
        plan = json.loads(output.getvalue())
        self.assertEqual(plan["measurements"], 17)
        self.assertEqual(plan["gpu_count"], 1)
        self.assertEqual(plan["max_tensor_workspace_bytes"], 10 * 1024**3)


if __name__ == "__main__":
    unittest.main()
