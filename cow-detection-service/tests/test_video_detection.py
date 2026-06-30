import unittest
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.detector import Detector
from app.main import app, settings


class VideoDetectionTests(unittest.TestCase):
    def test_detect_video_rejects_empty_video(self):
        client = TestClient(app)

        response = client.post(
            "/detect/video",
            files={"video": ("empty.mp4", b"", "video/mp4")},
        )

        self.assertEqual(response.status_code, 400)

    def test_video_output_routes_serve_files(self):
        client = TestClient(app)
        settings.create_dirs()
        uploaded = settings.video_uploads_dir / "sample.mp4"
        annotated = settings.video_annotated_dir / "sample_result.mp4"
        uploaded.write_bytes(b"fake video")
        annotated.write_bytes(b"fake result video")

        upload_response = client.get("/outputs/videos/uploads/sample.mp4")
        annotated_response = client.get("/outputs/videos/annotated/sample_result.mp4")

        self.assertEqual(upload_response.status_code, 200)
        self.assertEqual(annotated_response.status_code, 200)

    def test_detector_counts_unique_video_tracks(self):
        import cv2
        import numpy as np

        class FakeTensor:
            def __init__(self, value):
                self.value = np.array(value)

            def cpu(self):
                return self

            def numpy(self):
                return self.value

        class FakeBoxes:
            xyxy = FakeTensor([[2, 2, 12, 12]])
            conf = FakeTensor([0.9])
            cls = FakeTensor([0])
            id = FakeTensor([7])

        class FakeResult:
            boxes = FakeBoxes()

        class FakeModel:
            names = {0: "cow"}

            def track(self, *args, **kwargs):
                return [FakeResult()]

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            settings_for_test = Settings(project_root=root / "service", data_root=root / "data" / "cow-detection")
            video_path = root / "sample.mp4"
            writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 5, (32, 32))
            writer.write(np.zeros((32, 32, 3), dtype=np.uint8))
            writer.write(np.zeros((32, 32, 3), dtype=np.uint8))
            writer.release()

            detector = Detector(settings_for_test)
            detector._model = FakeModel()
            result = detector.detect_video(video_path.read_bytes(), "sample.mp4")

            self.assertTrue(result["success"])
            self.assertEqual(result["unique_cow_count"], 1)
            self.assertEqual(result["tracks"][0]["track_id"], 7)
            self.assertTrue((settings_for_test.video_annotated_dir / Path(result["video_url"]).name).exists())

    def test_detector_writes_browser_playable_video_codec(self):
        import cv2
        import numpy as np

        class FakeTensor:
            def __init__(self, value):
                self.value = np.array(value)

            def cpu(self):
                return self

            def numpy(self):
                return self.value

        class FakeBoxes:
            xyxy = FakeTensor([])
            conf = FakeTensor([])
            cls = FakeTensor([])
            id = None

        class FakeResult:
            boxes = FakeBoxes()

        class FakeModel:
            names = {0: "cow"}

            def track(self, *args, **kwargs):
                return [FakeResult()]

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            settings_for_test = Settings(project_root=root / "service", data_root=root / "data" / "cow-detection")
            video_path = root / "sample.mp4"
            writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 5, (32, 32))
            writer.write(np.zeros((32, 32, 3), dtype=np.uint8))
            writer.release()

            detector = Detector(settings_for_test)
            detector._model = FakeModel()
            result = detector.detect_video(video_path.read_bytes(), "sample.mp4")

            output_path = settings_for_test.video_annotated_dir / Path(result["video_url"]).name
            capture = cv2.VideoCapture(str(output_path))
            fourcc = int(capture.get(cv2.CAP_PROP_FOURCC) or 0)
            capture.release()
            codec = "".join(chr((fourcc >> 8 * index) & 0xFF) for index in range(4)).strip("\x00").lower()

            self.assertIn(codec, {"h264", "avc1"})


if __name__ == "__main__":
    unittest.main()
