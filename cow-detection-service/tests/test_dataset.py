import tempfile
import unittest
from pathlib import Path

from app.config import Settings
from app.dataset import (
    DetectionLabel,
    find_uploaded_image,
    format_yolo_label,
    save_annotation_for_uploaded_image,
    save_labeled_sample,
    xyxy_to_yolo,
)


class DatasetTests(unittest.TestCase):
    def test_xyxy_to_yolo_clips_and_normalizes_box(self):
        result = xyxy_to_yolo({"x1": -10, "y1": 20, "x2": 210, "y2": 120}, image_width=200, image_height=100)

        self.assertEqual(result, (0.5, 0.6, 1.0, 0.8))

    def test_format_yolo_label_uses_six_decimal_places(self):
        line = format_yolo_label(class_id=0, yolo_box=(0.5, 0.6, 1.0, 0.8))

        self.assertEqual(line, "0 0.500000 0.600000 1.000000 0.800000")

    def test_save_labeled_sample_writes_image_and_matching_label_file(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            settings = Settings(project_root=root / "service", data_root=root / "data" / "cow-detection")
            image_bytes = (
                b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x02\x00\x00\x00\x02"
                b"\x08\x02\x00\x00\x00\xfd\xd4\x9as\x00\x00\x00\x16IDATx\x9cc\xf8\xff"
                b"\xff?\x03\x03\x03\x13\x03\x03\x00\x1c\xee\x03\xfd\x88\xdb\x9b\x0b"
                b"\x00\x00\x00\x00IEND\xaeB`\x82"
            )
            labels = [DetectionLabel(label="cow", box={"x1": 0, "y1": 0, "x2": 2, "y2": 2})]

            saved = save_labeled_sample(settings, image_bytes, "sample.png", labels, split="train")

            self.assertTrue(saved.image_path.exists())
            self.assertTrue(saved.label_path.exists())
            self.assertEqual(saved.label_path.read_text(encoding="utf-8").strip(), "0 0.500000 0.500000 1.000000 1.000000")

    def test_save_labeled_sample_can_target_named_dataset(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            settings = Settings(project_root=root / "service", data_root=root / "data" / "cow-detection")
            settings.create_dataset_dirs("selected")
            image_bytes = (
                b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x02\x00\x00\x00\x02"
                b"\x08\x02\x00\x00\x00\xfd\xd4\x9as\x00\x00\x00\x16IDATx\x9cc\xf8\xff"
                b"\xff?\x03\x03\x03\x13\x03\x03\x00\x1c\xee\x03\xfd\x88\xdb\x9b\x0b"
                b"\x00\x00\x00\x00IEND\xaeB`\x82"
            )
            labels = [DetectionLabel(label="cow", box={"x1": 0, "y1": 0, "x2": 2, "y2": 2})]

            saved = save_labeled_sample(settings, image_bytes, "sample.png", labels, split="val", dataset_name="selected")

            self.assertTrue(saved.image_path.exists())
            self.assertIn("selected", str(saved.image_path))
            self.assertIn("valid", str(saved.image_path))
            self.assertEqual(saved.label_path.read_text(encoding="utf-8").strip(), "0 0.500000 0.500000 1.000000 1.000000")

    def test_save_annotation_for_uploaded_image_uses_image_id(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            settings = Settings(project_root=root / "service", data_root=root / "data" / "cow-detection")
            settings.create_dirs()
            image_bytes = (
                b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x02\x00\x00\x00\x02"
                b"\x08\x02\x00\x00\x00\xfd\xd4\x9as\x00\x00\x00\x16IDATx\x9cc\xf8\xff"
                b"\xff?\x03\x03\x03\x13\x03\x03\x00\x1c\xee\x03\xfd\x88\xdb\x9b\x0b"
                b"\x00\x00\x00\x00IEND\xaeB`\x82"
            )
            uploaded = settings.uploads_dir / "upload_abc123.png"
            uploaded.write_bytes(image_bytes)
            labels = [DetectionLabel(label="cow", box={"x1": 0, "y1": 0, "x2": 2, "y2": 2})]

            found = find_uploaded_image(settings, "upload_abc123")
            saved = save_annotation_for_uploaded_image(settings, "upload_abc123", labels, split="val")

            self.assertEqual(found, uploaded)
            self.assertTrue(saved.image_path.exists())
            self.assertIn("val", str(saved.image_path))
            self.assertEqual(saved.label_path.read_text(encoding="utf-8").strip(), "0 0.500000 0.500000 1.000000 1.000000")

    def test_save_annotation_for_uploaded_image_can_target_named_dataset(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            settings = Settings(project_root=root / "service", data_root=root / "data" / "cow-detection")
            settings.create_dirs()
            settings.create_dataset_dirs("selected")
            image_bytes = (
                b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x02\x00\x00\x00\x02"
                b"\x08\x02\x00\x00\x00\xfd\xd4\x9as\x00\x00\x00\x16IDATx\x9cc\xf8\xff"
                b"\xff?\x03\x03\x03\x13\x03\x03\x00\x1c\xee\x03\xfd\x88\xdb\x9b\x0b"
                b"\x00\x00\x00\x00IEND\xaeB`\x82"
            )
            (settings.uploads_dir / "upload_abc123.png").write_bytes(image_bytes)
            labels = [DetectionLabel(label="cow", box={"x1": 0, "y1": 0, "x2": 2, "y2": 2})]

            saved = save_annotation_for_uploaded_image(settings, "upload_abc123", labels, split="train", dataset_name="selected")

            self.assertTrue(saved.image_path.exists())
            self.assertIn("selected", str(saved.image_path))
            self.assertIn("train", str(saved.image_path))


if __name__ == "__main__":
    unittest.main()
