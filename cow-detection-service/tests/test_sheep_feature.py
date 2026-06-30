import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

import app.main as main_module
from app.config import Settings
from app.detector import Detector
from app.main import app, sheep_settings
from app.trainer import TrainingManager


PNG_2X2 = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x02\x00\x00\x00\x02"
    b"\x08\x02\x00\x00\x00\xfd\xd4\x9as\x00\x00\x00\x16IDATx\x9cc\xf8\xff"
    b"\xff?\x03\x03\x03\x13\x03\x03\x00\x1c\xee\x03\xfd\x88\xdb\x9b\x0b"
    b"\x00\x00\x00\x00IEND\xaeB`\x82"
)


class FakeResult:
    boxes = None


class FakeModel:
    names = {0: "sheep"}

    def __call__(self, *args, **kwargs):
        return [FakeResult()]


class TemporarySheepRuntime:
    def __enter__(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        root = Path(self.temp_dir.name)
        self.settings = Settings.for_species("sheep", project_root=root / "cow-detection-service")
        self.settings.create_dirs()
        (self.settings.model_dir / "best.pt").write_bytes(b"fake model")
        self.detector = Detector(self.settings)
        self.detector._model = FakeModel()
        self.trainer = TrainingManager(self.settings)
        self.original_settings = main_module.sheep_settings
        self.original_detector = main_module.sheep_detector
        self.original_trainer = main_module.sheep_trainer
        main_module.sheep_settings = self.settings
        main_module.sheep_detector = self.detector
        main_module.sheep_trainer = self.trainer
        return self

    def __exit__(self, exc_type, exc, tb):
        main_module.sheep_settings = self.original_settings
        main_module.sheep_detector = self.original_detector
        main_module.sheep_trainer = self.original_trainer
        self.temp_dir.cleanup()


class SheepFeatureTests(unittest.TestCase):
    def test_sheep_settings_use_isolated_data_root_and_model(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            service_root = root / "cow-detection-service"
            service_root.mkdir(parents=True)

            settings = Settings.for_species("sheep", project_root=service_root)

            self.assertEqual(settings.data_root, (root / "data" / "sheep-detection").resolve())
            self.assertEqual(settings.active_model_name, "best.pt")
            self.assertEqual(settings.class_name, "sheep")
            self.assertEqual(settings.model_dir, (root / "data" / "sheep-detection" / "models").resolve())

    def test_sheep_routes_expose_health_dataset_models_and_training_status(self):
        client = TestClient(app)
        sheep_settings.create_dirs()

        health = client.get("/sheep/health")
        dataset = client.get("/sheep/dataset/status")
        models = client.get("/sheep/models")
        training = client.get("/sheep/train/status")

        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json()["active_model"], "best.pt")
        self.assertEqual(dataset.status_code, 200)
        self.assertIn("sheep-detection", dataset.json()["data_yaml"])
        self.assertEqual(models.status_code, 200)
        self.assertIn("best.pt", models.json()["models"])
        self.assertEqual(training.status_code, 200)
        self.assertEqual(training.json()["status"]["state"], "idle")

    def test_sheep_video_output_routes_serve_files(self):
        client = TestClient(app)
        sheep_settings.create_dirs()
        uploaded = sheep_settings.video_uploads_dir / "sample.mp4"
        annotated = sheep_settings.video_annotated_dir / "sample_result.mp4"
        uploaded.write_bytes(b"fake video")
        annotated.write_bytes(b"fake result video")

        upload_response = client.get("/sheep/outputs/videos/uploads/sample.mp4")
        annotated_response = client.get("/sheep/outputs/videos/annotated/sample_result.mp4")

        self.assertEqual(upload_response.status_code, 200)
        self.assertEqual(annotated_response.status_code, 200)

    def test_sheep_annotation_page_uses_species_aware_static_app(self):
        client = TestClient(app)

        response = client.get("/sheep/annotate")

        self.assertEqual(response.status_code, 200)
        self.assertIn("标注修正台", response.text)
        self.assertIn("/static/annotate.js", response.text)

    def test_sheep_annotation_detect_and_save_write_to_sheep_dataset(self):
        client = TestClient(app)
        with TemporarySheepRuntime() as runtime:
            runtime.settings.create_dataset_dirs("selected")
            detect_response = client.post(
                "/sheep/annotation/detect",
                files={"image": ("sample.png", PNG_2X2, "image/png")},
                data={"conf": "0.25", "iou": "0.45"},
            )

            self.assertEqual(detect_response.status_code, 200)
            detected = detect_response.json()
            self.assertEqual(detected["cow_count"], 0)
            self.assertTrue(detected["original_image_url"].startswith("/sheep/outputs/uploads/"))

            save_response = client.post(
                "/sheep/annotation/save",
                json={
                    "image_id": detected["image_id"],
                    "dataset_name": "selected",
                    "split": "val",
                    "detections": [{"label": "sheep", "box": {"x1": 0, "y1": 0, "x2": 2, "y2": 2}}],
                },
            )

            self.assertEqual(save_response.status_code, 200)
            saved = save_response.json()
            self.assertEqual(saved["labels_written"], 1)
            self.assertIn("sheep-detection", saved["image_path"])
            self.assertIn("selected", saved["image_path"])
            self.assertIn("valid", saved["image_path"])
            self.assertTrue(Path(saved["label_path"]).exists())
            self.assertEqual(
                Path(saved["label_path"]).read_text(encoding="utf-8").strip(),
                "0 0.500000 0.500000 1.000000 1.000000",
            )

    def test_sheep_upload_labeled_writes_confirmed_sample_to_requested_split(self):
        client = TestClient(app)
        with TemporarySheepRuntime():
            response = client.post(
                "/sheep/dataset/upload-labeled",
                files={"image": ("sample.png", PNG_2X2, "image/png")},
                data={
                    "split": "train",
                    "detections": '[{"label":"sheep","box":{"x1":0,"y1":0,"x2":2,"y2":2}}]',
                },
            )

            self.assertEqual(response.status_code, 200)
            body = response.json()
            self.assertEqual(body["labels_written"], 1)
            self.assertIn("sheep-detection", body["image_path"])
            self.assertIn("train", body["image_path"])

    def test_sheep_training_run_names_are_species_specific(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            manager = TrainingManager(Settings.for_species("sheep", project_root=root / "service"))
            manager._state = "running"

            accepted = manager.start({"epochs": 1})

            self.assertFalse(accepted)
            self.assertEqual(manager.status()["state"], "running")


if __name__ == "__main__":
    unittest.main()
