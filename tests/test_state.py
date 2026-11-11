import unittest

from postsim.errors import CapacityExceeded
from postsim.state import StorageLedger


class StorageTests(unittest.TestCase):
    def test_rebinding_keeps_aliased_storage_until_last_view_is_released(self):
        ledger = StorageLedger({"gpu:0": 100})
        ledger.allocate("weight", "gpu:0", 40)
        ledger.bind("train", "weight")
        ledger.bind("alias", "weight")
        update = ledger.admit("update", (("new_weight", "gpu:0", 60),), (), ("train",),
                              completed_bindings=(("train", "new_weight"),))
        ledger.finish(update, completed=True)
        self.assertEqual(ledger.used("gpu:0"), 100)
        release = ledger.admit("release", (), (), ("alias",), released_views=("alias",))
        ledger.finish(release, completed=True)
        self.assertEqual(ledger.used("gpu:0"), 60)
        temporary = ledger.admit("temporary", (("scratch", "gpu:0", 20),), ("train",), ())
        ledger.finish(temporary, completed=False)
        self.assertEqual(ledger.used("gpu:0"), 60)
        ledger.unbind("train")
        ledger.release("new_weight")
        self.assertEqual(ledger.used("gpu:0"), 0)
        self.assertEqual(ledger.peak_bytes["gpu:0"], 100)

    def test_failed_admission_has_no_leak_or_peak_change(self):
        ledger = StorageLedger({"gpu:0": 100})
        ledger.allocate("weight", "gpu:0", 40)
        ledger.bind("train", "weight")
        before = ledger.snapshot()
        with self.assertRaises(CapacityExceeded):
            ledger.admit("op", (("temporary1", "gpu:0", 30), ("temporary2", "gpu:0", 40)),
                         (), ("train",))
        self.assertEqual(before, ledger.snapshot())


if __name__ == "__main__":
    unittest.main()
