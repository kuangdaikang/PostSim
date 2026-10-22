import unittest
from unittest.mock import patch

from postsim.experiments import verl_host_probe as host


class HostProbeTests(unittest.TestCase):
    def test_thread_clocks_nested_intervals_and_other_thread_envelope(self):
        collector = host.RoleCollector("actor_update", 100, 10, 1)

        class Unit:
            _module_fqn = "model.layers.0"

        def nested(unit):
            return "unchanged"

        measured = host._wrap(nested, "fsdp", "pre_forward")
        with patch.object(host, "_active", collector), \
                patch.object(host.threading, "get_native_id", return_value=2), \
                patch.object(host.time, "monotonic_ns", side_effect=[120, 170]), \
                patch.object(host.time, "thread_time_ns", side_effect=[30, 40]):
            self.assertEqual(measured(Unit()), "unchanged")
        collector.records.extend([
            ("tensor_sync", "tensor", "item", 2, 130, 160, 32, 36),
            ("fsdp", "model.layers.1", "pre_forward", 2, 180, 210, 45, 50),
            ("fsdp", "root", "post_forward", 1, 115, 130, 12, 17),
        ])
        summary = collector.finish(220, 30)
        threads = {row["native_thread_id"]: row for row in summary["threads"]}
        self.assertEqual(summary["role_thread_cpu_ns"], 20)
        self.assertEqual(threads[2]["observed_cpu_union_ns"], 15)
        self.assertEqual(threads[2]["observed_cpu_envelope_ns"], 20)
        self.assertEqual(threads[2]["observed_wall_union_ns"], 80)
        self.assertEqual(threads[2]["tensor_sync_wall_union_ns"], 30)
        self.assertEqual(threads[2]["tensor_sync_cpu_union_ns"], 4)
        self.assertEqual(summary["hook_cpu_union_ns"], 20)
        self.assertEqual(summary["role_and_other_observed_thread_cpu_envelope_ns"], 40)
        self.assertEqual(len(summary["groups"]), 4)


if __name__ == "__main__":
    unittest.main()
