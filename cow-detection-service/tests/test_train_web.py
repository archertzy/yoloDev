import unittest

from fastapi.testclient import TestClient

from app.main import app


class TrainWebTests(unittest.TestCase):
    def test_train_web_page_is_available(self):
        client = TestClient(app)

        response = client.get("/train-web")

        self.assertEqual(response.status_code, 200)
        self.assertIn("/static/train-web.js", response.text)
        self.assertIn("stopButton", response.text)

    def test_admin_page_is_available(self):
        client = TestClient(app)

        response = client.get("/admin")

        self.assertEqual(response.status_code, 200)
        self.assertIn("/static/admin.js", response.text)
        self.assertIn("stopTraining", response.text)
        self.assertIn("视频检测", response.text)
        self.assertIn("videoForm", response.text)

    def test_stop_training_rejects_when_idle(self):
        client = TestClient(app)

        response = client.post("/train/stop")

        self.assertEqual(response.status_code, 409)

    def test_dataset_status_returns_train_and_val_counts(self):
        client = TestClient(app)

        response = client.get("/dataset/status")

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertTrue(body["success"])
        self.assertIn("train", body)
        self.assertIn("val", body)
        self.assertIn("images", body["train"])
        self.assertIn("labels", body["train"])


if __name__ == "__main__":
    unittest.main()
