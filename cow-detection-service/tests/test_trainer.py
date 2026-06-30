import tempfile
import unittest
from pathlib import Path

from app.config import Settings
from app.trainer import TrainingManager


class TrainerTests(unittest.TestCase):
    def test_status_starts_idle(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            manager = TrainingManager(Settings(project_root=root / "service", data_root=root / "data" / "cow-detection"))

            self.assertEqual(manager.status()["state"], "idle")

    def test_start_rejects_second_job_while_running(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            manager = TrainingManager(Settings(project_root=root / "service", data_root=root / "data" / "cow-detection"))
            manager._state = "running"

            accepted = manager.start({"epochs": 1})

            self.assertFalse(accepted)
            self.assertEqual(manager.status()["state"], "running")


if __name__ == "__main__":
    unittest.main()
