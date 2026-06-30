import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from app.auth import AuthService
from app.config import Settings
from app import main as main_module


class AuthApiTests(unittest.TestCase):
    def test_auth_api_login_and_create_user(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            old_auth_service = main_module.auth_service
            main_module.auth_service = AuthService(
                Settings(
                    project_root=root / "service",
                    data_root=root / "data" / "cow-detection",
                    initial_admin_username="admin",
                    initial_admin_password="admin123",
                )
            )
            try:
                client = TestClient(main_module.app)

                users_without_token = client.get("/admin/users")
                self.assertEqual(users_without_token.status_code, 401)

                login = client.post("/auth/login", json={"username": "admin", "password": "admin123"})
                self.assertEqual(login.status_code, 200)
                token = login.json()["token"]
                headers = {"Authorization": f"Bearer {token}"}

                me = client.get("/auth/me", headers=headers)
                self.assertEqual(me.status_code, 200)
                self.assertEqual(me.json()["user"]["username"], "admin")

                created = client.post(
                    "/admin/users",
                    headers=headers,
                    json={"username": "operator", "password": "operator123", "nickname": "Operator"},
                )
                self.assertEqual(created.status_code, 200)
                user_id = created.json()["user"]["id"]

                disabled = client.post(f"/admin/users/{user_id}/status", headers=headers, json={"status": 0})
                self.assertEqual(disabled.status_code, 200)
                self.assertEqual(disabled.json()["user"]["status"], 0)
            finally:
                main_module.auth_service = old_auth_service


if __name__ == "__main__":
    unittest.main()
