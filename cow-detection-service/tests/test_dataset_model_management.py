import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

import app.main as main_module
from app.config import Settings
from app.detector import Detector
from app.main import app
from app.trainer import TrainingManager


PNG_2X2 = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x02\x00\x00\x00\x02"
    b"\x08\x02\x00\x00\x00\xfd\xd4\x9as\x00\x00\x00\x16IDATx\x9cc\xf8\xff"
    b"\xff?\x03\x03\x03\x13\x03\x03\x00\x1c\xee\x03\xfd\x88\xdb\x9b\x0b"
    b"\x00\x00\x00\x00IEND\xaeB`\x82"
)


class IsolatedSheepRuntime:
    def __enter__(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        root = Path(self.temp_dir.name)
        self.settings = Settings.for_species("sheep", project_root=root / "service")
        self.settings.create_dirs()
        (self.settings.model_dir / "best.pt").write_bytes(b"base model")
        (self.settings.model_dir / "candidate.pt").write_bytes(b"candidate model")
        self.detector = Detector(self.settings)
        self.trainer = TrainingManager(self.settings)
        self.original_settings = main_module.sheep_settings
        self.original_detector = main_module.sheep_detector
        self.original_trainer = main_module.sheep_trainer
        self.original_training_model = main_module.sheep_training_model_name
        main_module.sheep_settings = self.settings
        main_module.sheep_detector = self.detector
        main_module.sheep_trainer = self.trainer
        main_module.sheep_training_model_name = "best.pt"
        return self

    def __exit__(self, exc_type, exc, tb):
        main_module.sheep_settings = self.original_settings
        main_module.sheep_detector = self.original_detector
        main_module.sheep_trainer = self.original_trainer
        main_module.sheep_training_model_name = self.original_training_model
        self.temp_dir.cleanup()


class IsolatedCowRuntime:
    def __enter__(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        root = Path(self.temp_dir.name)
        self.settings = Settings.for_species("cow", project_root=root / "service")
        self.settings.create_dirs()
        (self.settings.model_dir / "cow.pt").write_bytes(b"base model")
        (self.settings.model_dir / "candidate.pt").write_bytes(b"candidate model")
        self.detector = Detector(self.settings)
        self.trainer = TrainingManager(self.settings)
        self.original_settings = main_module.settings
        self.original_detector = main_module.detector
        self.original_trainer = main_module.trainer
        self.original_training_model = main_module.training_model_name
        main_module.settings = self.settings
        main_module.detector = self.detector
        main_module.trainer = self.trainer
        main_module.training_model_name = "cow.pt"
        return self

    def __exit__(self, exc_type, exc, tb):
        main_module.settings = self.original_settings
        main_module.detector = self.original_detector
        main_module.trainer = self.original_trainer
        main_module.training_model_name = self.original_training_model
        self.temp_dir.cleanup()


class DatasetModelManagementTests(unittest.TestCase):
    def test_create_rename_and_list_sheep_datasets(self):
        client = TestClient(app)
        with IsolatedSheepRuntime() as runtime:
            create_response = client.post("/sheep/datasets", json={"name": "clean-v1"})

            self.assertEqual(create_response.status_code, 200)
            created = create_response.json()
            self.assertEqual(created["dataset"]["name"], "clean-v1")
            self.assertTrue((runtime.settings.datasets_dir / "clean-v1" / "data.yaml").exists())

            rename_response = client.post(
                "/sheep/datasets/rename",
                json={"old_name": "clean-v1", "new_name": "clean-v2"},
            )
            list_response = client.get("/sheep/datasets")

            self.assertEqual(rename_response.status_code, 200)
            self.assertFalse((runtime.settings.datasets_dir / "clean-v1").exists())
            self.assertTrue((runtime.settings.datasets_dir / "clean-v2").exists())
            self.assertEqual(list_response.status_code, 200)
            self.assertIn("default", [item["name"] for item in list_response.json()["datasets"]])
            self.assertIn("clean-v2", [item["name"] for item in list_response.json()["datasets"]])

    def test_list_samples_and_import_selected_pairs_to_new_dataset(self):
        client = TestClient(app)
        with IsolatedSheepRuntime() as runtime:
            image = runtime.settings.image_split_dir("train") / "sample.png"
            label = runtime.settings.label_split_dir("train") / "sample.txt"
            image.write_bytes(PNG_2X2)
            label.write_text("0 0.500000 0.500000 1.000000 1.000000\n", encoding="utf-8")
            client.post("/sheep/datasets", json={"name": "selected"})

            samples_response = client.get("/sheep/datasets/default/samples?split=train")
            import_response = client.post(
                "/sheep/datasets/selected/import-samples",
                json={
                    "source_dataset": "default",
                    "source_split": "train",
                    "target_split": "valid",
                    "filenames": ["sample.png"],
                },
            )

            self.assertEqual(samples_response.status_code, 200)
            samples = samples_response.json()["samples"]
            self.assertEqual(samples[0]["filename"], "sample.png")
            self.assertTrue(samples[0]["has_label"])
            self.assertEqual(samples[0]["box_count"], 1)
            self.assertEqual(import_response.status_code, 200)
            self.assertEqual(import_response.json()["copied"], 1)
            target_root = runtime.settings.dataset_root_for("selected")
            self.assertTrue((target_root / "valid" / "images" / "sample.png").exists())
            self.assertTrue((target_root / "valid" / "labels" / "sample.txt").exists())

    def test_sheep_models_can_be_renamed_and_training_model_selected_separately(self):
        client = TestClient(app)
        with IsolatedSheepRuntime() as runtime:
            rename_response = client.post(
                "/sheep/models/rename",
                json={"old_name": "candidate.pt", "new_name": "clean-v1.pt"},
            )
            training_model_response = client.post(
                "/sheep/models/training-base",
                json={"model_name": "clean-v1.pt"},
            )
            models_response = client.get("/sheep/models")

            self.assertEqual(rename_response.status_code, 200)
            self.assertFalse((runtime.settings.model_dir / "candidate.pt").exists())
            self.assertTrue((runtime.settings.model_dir / "clean-v1.pt").exists())
            self.assertEqual(training_model_response.status_code, 200)
            self.assertEqual(training_model_response.json()["training_model"], "clean-v1.pt")
            self.assertEqual(models_response.status_code, 200)
            self.assertEqual(models_response.json()["training_model"], "clean-v1.pt")

    def test_create_rename_and_list_cow_datasets(self):
        client = TestClient(app)
        with IsolatedCowRuntime() as runtime:
            create_response = client.post("/datasets", json={"name": "clean-v1"})

            self.assertEqual(create_response.status_code, 200)
            created = create_response.json()
            self.assertEqual(created["dataset"]["name"], "clean-v1")
            self.assertTrue((runtime.settings.datasets_dir / "clean-v1" / "data.yaml").exists())

            rename_response = client.post(
                "/datasets/rename",
                json={"old_name": "clean-v1", "new_name": "clean-v2"},
            )
            list_response = client.get("/datasets")

            self.assertEqual(rename_response.status_code, 200)
            self.assertFalse((runtime.settings.datasets_dir / "clean-v1").exists())
            self.assertTrue((runtime.settings.datasets_dir / "clean-v2").exists())
            self.assertEqual(list_response.status_code, 200)
            self.assertIn("default", [item["name"] for item in list_response.json()["datasets"]])
            self.assertIn("clean-v2", [item["name"] for item in list_response.json()["datasets"]])

    def test_list_cow_samples_and_import_selected_pairs_to_new_dataset(self):
        client = TestClient(app)
        with IsolatedCowRuntime() as runtime:
            image = runtime.settings.image_split_dir("train") / "sample.png"
            label = runtime.settings.label_split_dir("train") / "sample.txt"
            image.write_bytes(PNG_2X2)
            label.write_text("0 0.500000 0.500000 1.000000 1.000000\n", encoding="utf-8")
            client.post("/datasets", json={"name": "selected"})

            samples_response = client.get("/datasets/default/samples?split=train")
            import_response = client.post(
                "/datasets/selected/import-samples",
                json={
                    "source_dataset": "default",
                    "source_split": "train",
                    "target_split": "valid",
                    "filenames": ["sample.png"],
                },
            )

            self.assertEqual(samples_response.status_code, 200)
            samples = samples_response.json()["samples"]
            self.assertEqual(samples[0]["filename"], "sample.png")
            self.assertTrue(samples[0]["has_label"])
            self.assertEqual(samples[0]["box_count"], 1)
            self.assertEqual(import_response.status_code, 200)
            self.assertEqual(import_response.json()["copied"], 1)
            target_root = runtime.settings.dataset_root_for("selected")
            self.assertTrue((target_root / "valid" / "images" / "sample.png").exists())
            self.assertTrue((target_root / "valid" / "labels" / "sample.txt").exists())

    def test_cow_models_can_be_renamed_and_training_model_selected_separately(self):
        client = TestClient(app)
        with IsolatedCowRuntime() as runtime:
            rename_response = client.post(
                "/models/rename",
                json={"old_name": "candidate.pt", "new_name": "clean-v1.pt"},
            )
            training_model_response = client.post(
                "/models/training-base",
                json={"model_name": "clean-v1.pt"},
            )
            models_response = client.get("/models")

            self.assertEqual(rename_response.status_code, 200)
            self.assertFalse((runtime.settings.model_dir / "candidate.pt").exists())
            self.assertTrue((runtime.settings.model_dir / "clean-v1.pt").exists())
            self.assertEqual(training_model_response.status_code, 200)
            self.assertEqual(training_model_response.json()["training_model"], "clean-v1.pt")
            self.assertEqual(models_response.status_code, 200)
            self.assertEqual(models_response.json()["training_model"], "clean-v1.pt")


if __name__ == "__main__":
    unittest.main()
