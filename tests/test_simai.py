import csv
from pathlib import Path
import tempfile
import unittest

from postsim.backends.simai import AICBWorkloadSource, SimAIAnalytical, TrainingShape

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = ROOT.parent / "related_work_code/simai"
BINARY = ROOT.parent / ".artifacts/builds/simai_analytical/simai_analytical/SimAI_analytical"


@unittest.skipUnless(BINARY.is_file(), "Build the complete native SimAI-Analytical reference first")
class SimAITests(unittest.TestCase):
    def test_native_reference_executes_every_training_row_and_separates_report_time(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            source = AICBWorkloadSource(REPOSITORY).generate_fixture(TrainingShape(16), output / "source")
            result = SimAIAnalytical(REPOSITORY, BINARY).run(
                Path(source["source_path"]), output / "native", ranks=2, gpus_per_server=2,
                nvlink_bw=360, nic_bw=48.5, nics_per_server=1, gpu_type="H100")
            self.assertEqual(result["reported_layer_rows"], len(source["rows"]))
            with (output / "native/results/training-EndToEnd.csv").open() as stream:
                rows = list(csv.reader(stream))
            self.assertEqual([row[0] for row in rows[3:]], [row["name"] for row in source["rows"]])
            self.assertTrue(any("optimizer" in row[0] for row in rows[3:]))
            self.assertGreater(result["reported_total_us"] * 1000, result["scheduler_ticks"])
            self.assertFalse(result["scheduler_clock_includes_communication"])
            self.assertFalse(result["shared_clock_connected"])
            self.assertFalse(result["gpu_used"])


if __name__ == "__main__":
    unittest.main()
