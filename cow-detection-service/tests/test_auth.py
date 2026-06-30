import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

import jwt

from app.auth import AuthService
from app.config import Settings


class AuthServiceTests(unittest.TestCase):
    def test_default_admin_can_login_and_manage_users(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            settings = Settings(
                project_root=root / "service",
                data_root=root / "data" / "cow-detection",
                initial_admin_username="admin",
                initial_admin_password="admin123",
            )
            service = AuthService(settings)

            login = service.login("admin", "admin123")
            self.assertIn("token", login)
            self.assertEqual(login["user"]["username"], "admin")

            current = service.authenticate_token(login["token"])
            self.assertEqual(current["username"], "admin")

            created = service.create_user("operator", "operator123", "Operator", "admin")
            self.assertEqual(created["username"], "operator")
            self.assertEqual(len(service.list_users()), 2)

            disabled = service.update_status(created["id"], 0)
            self.assertEqual(disabled["status"], 0)

            reset = service.reset_password(created["id"], "newpass123")
            self.assertEqual(reset["username"], "operator")
            service.update_status(created["id"], 1)
            self.assertIn("token", service.login("operator", "newpass123"))

    def test_login_token_expires_after_configured_three_days(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            settings = Settings(
                project_root=root / "service",
                data_root=root / "data" / "cow-detection",
                initial_admin_username="admin",
                initial_admin_password="admin123",
                jwt_expire_hours=72,
            )
            service = AuthService(settings)

            login = service.login("admin", "admin123")
            payload = jwt.decode(login["token"], settings.jwt_secret, algorithms=["HS256"])
            expires_at = datetime.fromtimestamp(payload["exp"], timezone.utc)
            remaining_hours = (expires_at - datetime.now(timezone.utc)).total_seconds() / 3600

            self.assertGreater(remaining_hours, 71.9)
            self.assertLessEqual(remaining_hours, 72)


if __name__ == "__main__":
    unittest.main()
