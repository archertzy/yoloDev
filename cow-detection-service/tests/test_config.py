import tempfile
import unittest
from pathlib import Path

from app.config import Settings


class SettingsDatasetTests(unittest.TestCase):
    def test_uses_data_root_for_runtime_files(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            service_root = root / "cow-detection-service"
            service_root.mkdir(parents=True)
            data_root = (root / "data" / "cow-detection").resolve()

            settings = Settings(project_root=service_root)

            self.assertEqual(settings.data_root, data_root)
            self.assertEqual(settings.model_dir, data_root / "models")
            self.assertEqual(settings.outputs_root, data_root / "outputs")
            self.assertEqual(settings.video_uploads_dir, data_root / "outputs" / "videos" / "uploads")
            self.assertEqual(settings.video_annotated_dir, data_root / "outputs" / "videos" / "annotated")
            self.assertEqual(settings.dataset_root, data_root / "dataset")
            self.assertEqual(settings.data_yaml_path, data_root / "dataset" / "data.yaml")
            self.assertEqual(settings.image_split_dir("train"), data_root / "dataset" / "train" / "images")
            self.assertEqual(settings.label_split_dir("val"), data_root / "dataset" / "valid" / "labels")

    def test_can_override_data_root(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            service_root = root / "cow-detection-service"
            data_root = (root / "custom-data").resolve()
            service_root.mkdir(parents=True)

            settings = Settings(project_root=service_root, data_root=data_root)

            self.assertEqual(settings.data_root, data_root)
            self.assertEqual(settings.model_dir, data_root / "models")

    def test_generated_data_yaml_uses_relative_dataset_entries(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            service_root = root / "cow-detection-service"
            service_root.mkdir(parents=True)

            settings = Settings(project_root=service_root)
            yaml_text = settings.default_data_yaml()

            self.assertNotIn("path:", yaml_text)
            self.assertIn("train: train/images", yaml_text)
            self.assertIn("val: valid/images", yaml_text)
            self.assertIn("test: test/images", yaml_text)

    def test_formats_paths_relative_to_project_root(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            service_root = root / "cow-detection-service"
            service_root.mkdir(parents=True)
            settings = Settings(project_root=service_root)

            relative = settings.project_relative_path(root / "data" / "cow-detection" / "models" / "cow.pt")

            self.assertEqual(relative, "../data/cow-detection/models/cow.pt")


if __name__ == "__main__":
    unittest.main()
