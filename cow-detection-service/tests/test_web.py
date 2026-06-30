import unittest

from fastapi.testclient import TestClient

from app.main import app


class WebPageTests(unittest.TestCase):
    def test_web_page_is_available(self):
        client = TestClient(app)

        response = client.get("/web")

        self.assertEqual(response.status_code, 200)
        self.assertIn("图片识别测试台", response.text)
        self.assertNotIn("YOLO", response.text)
        self.assertIn("/static/web.js", response.text)

    def test_sheep_web_page_uses_same_species_aware_static_app(self):
        client = TestClient(app)

        response = client.get("/sheep/web")

        self.assertEqual(response.status_code, 200)
        self.assertIn("图片识别测试台", response.text)
        self.assertNotIn("YOLO", response.text)
        self.assertIn("/static/web.js", response.text)


if __name__ == "__main__":
    unittest.main()
