import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from .config import Settings


class TrainingManager:
    """Manage background YOLO training in a separate process."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self._lock = threading.Lock()
        self._state = "idle"
        self._message = "ready"
        self._started_at: str | None = None
        self._finished_at: str | None = None
        self._last_model: str | None = None
        self._process: subprocess.Popen | None = None
        self._result_path: Path | None = None
        self._run_name: str | None = None
        self._stop_requested = False

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "state": self._state,
                "message": self._message,
                "started_at": self._started_at,
                "finished_at": self._finished_at,
                "last_model": self._last_model,
                "pid": self._process.pid if self._process and self._process.poll() is None else None,
                "run_name": self._run_name,
            }

    def start(self, options: dict[str, Any]) -> bool:
        with self._lock:
            if self._state == "running":
                return False

            self.settings.create_dirs()
            run_name = f"{self.settings.class_name}_train_{time.strftime('%Y%m%d_%H%M%S')}"
            result_path = self.settings.train_runs_dir / f"{run_name}_result.json"
            env = os.environ.copy()
            prefix = f"{self.settings.species_name.upper()}_DETECTION"
            env["DETECTION_SPECIES"] = self.settings.species_name
            env[f"{prefix}_DATA_ROOT"] = str(self.settings.data_root)
            env[f"{prefix}_ACTIVE_MODEL"] = self.settings.active_model_name
            env[f"{prefix}_CLASS_NAME"] = self.settings.class_name
            env[f"{prefix}_CLASS_ID"] = str(self.settings.class_id)
            env[f"{prefix}_DEFAULT_DEVICE"] = self.settings.default_device

            command = [
                sys.executable,
                "-m",
                "app.train_worker",
                json.dumps(options),
                str(result_path),
                run_name,
            ]
            self._process = subprocess.Popen(command, cwd=str(self.settings.project_root), env=env)
            self._result_path = result_path
            self._run_name = run_name
            self._state = "running"
            self._message = "training started"
            self._started_at = time.strftime("%Y-%m-%d %H:%M:%S")
            self._finished_at = None
            self._stop_requested = False

        thread = threading.Thread(target=self._monitor_process, daemon=True)
        thread.start()
        return True

    def stop(self) -> bool:
        with self._lock:
            if self._state != "running" or not self._process or self._process.poll() is not None:
                return False
            process = self._process
            self._stop_requested = True
            self._message = "stopping training"

        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10)

        with self._lock:
            self._state = "stopped"
            self._message = "training stopped"
            self._finished_at = time.strftime("%Y-%m-%d %H:%M:%S")
        return True

    def _monitor_process(self) -> None:
        process = self._process
        result_path = self._result_path
        if not process:
            return

        return_code = process.wait()
        with self._lock:
            if self._stop_requested or self._state == "stopped":
                self._state = "stopped"
                self._message = "training stopped"
                self._finished_at = self._finished_at or time.strftime("%Y-%m-%d %H:%M:%S")
                return

            result = self._read_result(result_path)
            if return_code == 0 and result.get("state") == "succeeded":
                self._state = "succeeded"
                self._message = result.get("message") or "training completed"
                self._last_model = result.get("last_model") or self._last_model
            else:
                self._state = "failed"
                self._message = result.get("message") or f"training process exited with code {return_code}"
            self._finished_at = time.strftime("%Y-%m-%d %H:%M:%S")

    @staticmethod
    def _read_result(result_path: Path | None) -> dict[str, Any]:
        if not result_path or not result_path.exists():
            return {}
        try:
            return json.loads(result_path.read_text(encoding="utf-8"))
        except Exception:
            return {}
