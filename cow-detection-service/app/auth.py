import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import bcrypt
import jwt

from .config import Settings


class AuthService:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.init_database()

    def connect(self) -> sqlite3.Connection:
        self.settings.database_path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.settings.database_path)
        connection.row_factory = sqlite3.Row
        return connection

    def init_database(self) -> None:
        with closing(self.connect()) as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS admin_users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT NOT NULL UNIQUE,
                    password_hash TEXT NOT NULL,
                    nickname TEXT,
                    role TEXT NOT NULL DEFAULT 'admin',
                    status INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    last_login_at TEXT
                )
                """
            )
            count = connection.execute("SELECT COUNT(*) FROM admin_users").fetchone()[0]
            if count == 0:
                now = self.now()
                connection.execute(
                    """
                    INSERT INTO admin_users
                    (username, password_hash, nickname, role, status, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        self.settings.initial_admin_username,
                        self.hash_password(self.settings.initial_admin_password),
                        "系统管理员",
                        "super_admin",
                        1,
                        now,
                        now,
                    ),
                )
            connection.commit()

    def login(self, username: str, password: str) -> dict[str, Any]:
        user = self.get_user_by_username(username)
        if not user or not self.verify_password(password, user["password_hash"]):
            raise ValueError("用户名或密码错误")
        if int(user["status"]) != 1:
            raise ValueError("账号已停用")

        now = self.now()
        with closing(self.connect()) as connection:
            connection.execute("UPDATE admin_users SET last_login_at = ? WHERE id = ?", (now, user["id"]))
            connection.commit()

        user = self.get_user_by_id(int(user["id"]))
        token = self.create_token(user)
        return {"token": token, "user": self.public_user(user)}

    def create_user(self, username: str, password: str, nickname: str = "", role: str = "admin") -> dict[str, Any]:
        username = username.strip()
        if not username:
            raise ValueError("用户名不能为空")
        if len(password) < 6:
            raise ValueError("密码至少 6 位")

        now = self.now()
        try:
            with closing(self.connect()) as connection:
                cursor = connection.execute(
                    """
                    INSERT INTO admin_users
                    (username, password_hash, nickname, role, status, created_at, updated_at)
                    VALUES (?, ?, ?, ?, 1, ?, ?)
                    """,
                    (username, self.hash_password(password), nickname or username, role or "admin", now, now),
                )
                user_id = int(cursor.lastrowid)
                connection.commit()
        except sqlite3.IntegrityError as exc:
            raise ValueError("用户名已存在") from exc
        return self.public_user(self.get_user_by_id(user_id))

    def list_users(self) -> list[dict[str, Any]]:
        with closing(self.connect()) as connection:
            rows = connection.execute(
                """
                SELECT id, username, nickname, role, status, created_at, updated_at, last_login_at
                FROM admin_users
                ORDER BY id DESC
                """
            ).fetchall()
        return [dict(row) for row in rows]

    def update_status(self, user_id: int, status: int) -> dict[str, Any]:
        if status not in {0, 1}:
            raise ValueError("状态只能是 0 或 1")
        now = self.now()
        with closing(self.connect()) as connection:
            cursor = connection.execute(
                "UPDATE admin_users SET status = ?, updated_at = ? WHERE id = ?",
                (status, now, user_id),
            )
            if cursor.rowcount == 0:
                raise ValueError("用户不存在")
            connection.commit()
        return self.public_user(self.get_user_by_id(user_id))

    def reset_password(self, user_id: int, password: str) -> dict[str, Any]:
        if len(password) < 6:
            raise ValueError("密码至少 6 位")
        now = self.now()
        with closing(self.connect()) as connection:
            cursor = connection.execute(
                "UPDATE admin_users SET password_hash = ?, updated_at = ? WHERE id = ?",
                (self.hash_password(password), now, user_id),
            )
            if cursor.rowcount == 0:
                raise ValueError("用户不存在")
            connection.commit()
        return self.public_user(self.get_user_by_id(user_id))

    def authenticate_token(self, token: str) -> dict[str, Any]:
        try:
            payload = jwt.decode(token, self.settings.jwt_secret, algorithms=["HS256"])
            user_id = int(payload.get("sub"))
        except Exception as exc:
            raise ValueError("登录已过期") from exc
        user = self.get_user_by_id(user_id)
        if not user or int(user["status"]) != 1:
            raise ValueError("账号不可用")
        return self.public_user(user)

    def get_user_by_username(self, username: str) -> sqlite3.Row | None:
        with closing(self.connect()) as connection:
            return connection.execute("SELECT * FROM admin_users WHERE username = ?", (username,)).fetchone()

    def get_user_by_id(self, user_id: int) -> sqlite3.Row | None:
        with closing(self.connect()) as connection:
            return connection.execute("SELECT * FROM admin_users WHERE id = ?", (user_id,)).fetchone()

    def create_token(self, user: sqlite3.Row) -> str:
        expires_at = datetime.now(timezone.utc) + timedelta(hours=self.settings.jwt_expire_hours)
        payload = {
            "sub": str(user["id"]),
            "username": user["username"],
            "role": user["role"],
            "exp": expires_at,
        }
        return jwt.encode(payload, self.settings.jwt_secret, algorithm="HS256")

    @staticmethod
    def hash_password(password: str) -> str:
        return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")

    @staticmethod
    def verify_password(password: str, password_hash: str) -> bool:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))

    @staticmethod
    def public_user(user: sqlite3.Row | None) -> dict[str, Any]:
        if not user:
            return {}
        return {
            "id": user["id"],
            "username": user["username"],
            "nickname": user["nickname"],
            "role": user["role"],
            "status": user["status"],
            "created_at": user["created_at"],
            "updated_at": user["updated_at"],
            "last_login_at": user["last_login_at"],
        }

    @staticmethod
    def now() -> str:
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
