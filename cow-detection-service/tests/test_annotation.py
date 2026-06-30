import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

import app.main as main_module
from app.config import Settings
from app.detector import Detector
from app.main import app


PNG_2X2 = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x02\x00\x00\x00\x02"
    b"\x08\x02\x00\x00\x00\xfd\xd4\x9as\x00\x00\x00\x16IDATx\x9cc\xf8\xff"
    b"\xff?\x03\x03\x03\x13\x03\x03\x00\x1c\xee\x03\xfd\x88\xdb\x9b\x0b"
    b"\x00\x00\x00\x00IEND\xaeB`\x82"
)


class TemporaryCowSettings:
    def __enter__(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        root = Path(self.temp_dir.name)
        self.settings = Settings.for_species("cow", project_root=root / "service")
        self.settings.create_dirs()
        self.original_settings = main_module.settings
        main_module.settings = self.settings
        return self

    def __exit__(self, exc_type, exc, tb):
        main_module.settings = self.original_settings
        self.temp_dir.cleanup()


class AnnotationTests(unittest.TestCase):
    def test_annotate_page_is_available(self):
        client = TestClient(app)

        response = client.get("/annotate")

        self.assertEqual(response.status_code, 200)
        self.assertIn("标注修正台", response.text)
        self.assertIn("/static/annotate.js", response.text)
        self.assertIn("folderInput", response.text)
        self.assertIn("datasetInput", response.text)
        self.assertIn("保存并下一张", response.text)

    def test_annotation_save_rejects_missing_image_id(self):
        client = TestClient(app)

        response = client.post(
            "/annotation/save",
            json={"image_id": "missing_upload", "split": "train", "detections": []},
        )

        self.assertEqual(response.status_code, 404)

    def test_annotation_save_writes_to_requested_cow_dataset(self):
        client = TestClient(app)
        with TemporaryCowSettings() as runtime:
            runtime.settings.create_dataset_dirs("selected")
            (runtime.settings.uploads_dir / "upload_abc123.png").write_bytes(PNG_2X2)

            response = client.post(
                "/annotation/save",
                json={
                    "image_id": "upload_abc123",
                    "dataset_name": "selected",
                    "split": "val",
                    "detections": [{"label": "cow", "box": {"x1": 0, "y1": 0, "x2": 2, "y2": 2}}],
                },
            )

            self.assertEqual(response.status_code, 200)
            body = response.json()
            self.assertIn("selected", body["image_path"])
            self.assertIn("valid", body["image_path"])
            self.assertTrue(Path(body["label_path"]).exists())

    def test_detector_can_skip_annotated_image_for_annotation_flow(self):
        class FakeBoxes:
            pass

        class FakeResult:
            boxes = None

        class FakeModel:
            names = {0: "cow"}

            def __call__(self, *args, **kwargs):
                return [FakeResult()]

        import tempfile

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            settings = Settings(project_root=root / "service", data_root=root / "data" / "cow-detection")
            before = set(Path(settings.annotated_dir).glob("*.jpg"))
            detector = Detector(settings)
            detector._model = FakeModel()

            result = detector.detect_image(b"fake image bytes", "fake.jpg", save_annotated=False)
            after = set(Path(settings.annotated_dir).glob("*.jpg"))

            self.assertTrue(result["success"])
            self.assertIn("image_id", result)
            self.assertIn("original_image_url", result)
            self.assertNotIn("annotated_image_url", result)
            self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
