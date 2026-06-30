import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class Settings:
    """Centralized runtime paths and service settings."""

    project_root: Path = Path(__file__).resolve().parents[1]
    species_name: str = "cow"
    data_root: Path | None = None
    active_model_name: str = "cow.pt"
    class_name: str = "cow"
    class_id: int = 0
    default_device: str = "cpu"
    jwt_secret: str = "cow-detection-jwt-secret-change-me-2026"
    jwt_expire_hours: int = 72
    initial_admin_username: str = "admin"
    initial_admin_password: str = "admin123"

    @classmethod
    def for_species(cls, species_name: str, project_root: Path | None = None) -> "Settings":
        species = species_name.strip().lower()
        if species not in {"cow", "sheep"}:
            raise ValueError("species_name must be cow or sheep")
        return cls(
            project_root=project_root or cls.project_root,
            species_name=species,
            active_model_name="best.pt" if species == "sheep" else "cow.pt",
            class_name=species,
        )

    def __post_init__(self) -> None:
        self.project_root = Path(self.project_root).resolve()
        self.species_name = self.species_name.strip().lower()
        if self.species_name == "sheep":
            if self.active_model_name == "cow.pt":
                self.active_model_name = "best.pt"
            if self.class_name == "cow":
                self.class_name = "sheep"

        config = self._read_config_file()

        storage_config = config.get("storage", {})
        model_config = config.get("model", {})
        dataset_config = config.get("dataset", {})
        training_config = config.get("training", {})
        auth_config = config.get("auth", {})
        env_prefix = f"{self.species_name.upper()}_DETECTION"
        legacy_prefix = "COW_DETECTION" if self.species_name == "cow" else env_prefix
        config_data_root = storage_config.get("data_root") if self.species_name == "cow" else None
        config_active_model = model_config.get("active") if self.species_name == "cow" else None
        config_class_name = dataset_config.get("class_name") if self.species_name == "cow" else None
        config_class_id = dataset_config.get("class_id", self.class_id) if self.species_name == "cow" else self.class_id
        config_default_device = training_config.get("default_device") if self.species_name == "cow" else None

        data_root = (
            self.data_root
            or os.getenv(f"{env_prefix}_DATA_ROOT")
            or os.getenv(f"{legacy_prefix}_DATA_ROOT")
            or config_data_root
            or self.project_root.parent / "data" / f"{self.species_name}-detection"
        )
        self.data_root = self._resolve_path(data_root)

        self.active_model_name = (
            os.getenv(f"{env_prefix}_ACTIVE_MODEL")
            or os.getenv(f"{legacy_prefix}_ACTIVE_MODEL")
            or config_active_model
            or self.active_model_name
        )
        self.class_name = (
            os.getenv(f"{env_prefix}_CLASS_NAME")
            or os.getenv(f"{legacy_prefix}_CLASS_NAME")
            or config_class_name
            or self.class_name
        )
        self.class_id = int(
            os.getenv(f"{env_prefix}_CLASS_ID")
            or os.getenv(f"{legacy_prefix}_CLASS_ID")
            or config_class_id
        )
        self.default_device = (
            os.getenv(f"{env_prefix}_DEFAULT_DEVICE")
            or os.getenv(f"{legacy_prefix}_DEFAULT_DEVICE")
            or config_default_device
            or self.default_device
        )
        self.jwt_secret = (
            os.getenv("COW_DETECTION_JWT_SECRET")
            or auth_config.get("jwt_secret")
            or self.jwt_secret
        )
        self.jwt_expire_hours = int(
            os.getenv("COW_DETECTION_JWT_EXPIRE_HOURS")
            or auth_config.get("jwt_expire_hours", self.jwt_expire_hours)
        )
        self.initial_admin_username = (
            os.getenv("COW_DETECTION_INITIAL_ADMIN_USERNAME")
            or auth_config.get("initial_admin_username")
            or self.initial_admin_username
        )
        self.initial_admin_password = (
            os.getenv("COW_DETECTION_INITIAL_ADMIN_PASSWORD")
            or auth_config.get("initial_admin_password")
            or self.initial_admin_password
        )

    def _read_config_file(self) -> dict[str, Any]:
        config_path = self.project_root / "app" / "config.yaml"
        if not config_path.exists():
            return {}
        data = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        if not isinstance(data, dict):
            return {}
        return data

    def _resolve_path(self, value: str | os.PathLike[str] | Path) -> Path:
        path = Path(value)
        if not path.is_absolute():
            path = self.project_root / path
        return path.resolve()

    @property
    def model_dir(self) -> Path:
        return self.data_root / "models"

    @property
    def dataset_root(self) -> Path:
        return self.data_root / "dataset"

    @property
    def datasets_dir(self) -> Path:
        return self.data_root / "datasets"

    @property
    def outputs_root(self) -> Path:
        return self.data_root / "outputs"

    @property
    def annotated_dir(self) -> Path:
        return self.outputs_root / "annotated"

    @property
    def uploads_dir(self) -> Path:
        return self.outputs_root / "uploads"

    @property
    def train_runs_dir(self) -> Path:
        return self.outputs_root / "train_runs"

    @property
    def videos_dir(self) -> Path:
        return self.outputs_root / "videos"

    @property
    def video_uploads_dir(self) -> Path:
        return self.videos_dir / "uploads"

    @property
    def video_annotated_dir(self) -> Path:
        return self.videos_dir / "annotated"

    @property
    def active_model_path(self) -> Path:
        return self.model_dir / self.active_model_name

    @property
    def data_yaml_path(self) -> Path:
        return self.dataset_root / "data.yaml"

    @property
    def database_path(self) -> Path:
        return self.data_root / "app.db"

    def _dataset_split_name(self, split: str) -> str:
        if split == "val":
            return "valid"
        return split

    def safe_dataset_name(self, dataset_name: str) -> str:
        name = (dataset_name or "default").strip()
        if name == "default":
            return name
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", name):
            raise ValueError("dataset_name must use letters, numbers, underscores, or hyphens")
        return name

    def dataset_root_for(self, dataset_name: str = "default") -> Path:
        name = self.safe_dataset_name(dataset_name)
        if name == "default":
            return self.dataset_root
        return self.datasets_dir / name

    def data_yaml_path_for(self, dataset_name: str = "default") -> Path:
        return self.dataset_root_for(dataset_name) / "data.yaml"

    def image_split_dir(self, split: str) -> Path:
        split_name = self._dataset_split_name(split)
        split_first = self.dataset_root / split_name / "images"
        legacy = self.dataset_root / "images" / split
        if split_first.exists() or not legacy.exists():
            return split_first
        return legacy

    def image_split_dir_for(self, dataset_name: str, split: str) -> Path:
        name = self.safe_dataset_name(dataset_name)
        if name == "default":
            return self.image_split_dir(split)
        split_name = self._dataset_split_name(split)
        return self.dataset_root_for(name) / split_name / "images"

    def label_split_dir(self, split: str) -> Path:
        split_name = self._dataset_split_name(split)
        split_first = self.dataset_root / split_name / "labels"
        legacy = self.dataset_root / "labels" / split
        if split_first.exists() or not legacy.exists():
            return split_first
        return legacy

    def label_split_dir_for(self, dataset_name: str, split: str) -> Path:
        name = self.safe_dataset_name(dataset_name)
        if name == "default":
            return self.label_split_dir(split)
        split_name = self._dataset_split_name(split)
        return self.dataset_root_for(name) / split_name / "labels"

    def create_dirs(self) -> None:
        for path in [
            self.data_root,
            self.model_dir,
            self.outputs_root,
            self.annotated_dir,
            self.uploads_dir,
            self.train_runs_dir,
            self.videos_dir,
            self.video_uploads_dir,
            self.video_annotated_dir,
            self.dataset_root,
            self.datasets_dir,
            self.image_split_dir("train"),
            self.image_split_dir("val"),
            self.image_split_dir("test"),
            self.label_split_dir("train"),
            self.label_split_dir("val"),
            self.label_split_dir("test"),
        ]:
            path.mkdir(parents=True, exist_ok=True)

        self.write_data_yaml()

    def create_dataset_dirs(self, dataset_name: str = "default") -> None:
        self.safe_dataset_name(dataset_name)
        for path in [
            self.dataset_root_for(dataset_name),
            self.image_split_dir_for(dataset_name, "train"),
            self.image_split_dir_for(dataset_name, "val"),
            self.image_split_dir_for(dataset_name, "test"),
            self.label_split_dir_for(dataset_name, "train"),
            self.label_split_dir_for(dataset_name, "val"),
            self.label_split_dir_for(dataset_name, "test"),
        ]:
            path.mkdir(parents=True, exist_ok=True)
        self.write_data_yaml_for(dataset_name)

    def default_data_yaml(self, dataset_root: Path | None = None) -> str:
        return (
            "train: train/images\n"
            "val: valid/images\n"
            "test: test/images\n"
            f"nc: 1\n"
            f"names:\n  {self.class_id}: {self.class_name}\n"
        )

    def write_data_yaml(self) -> None:
        self.data_yaml_path.write_text(self.default_data_yaml(), encoding="utf-8")

    def write_data_yaml_for(self, dataset_name: str = "default") -> None:
        dataset_root = self.dataset_root_for(dataset_name)
        self.data_yaml_path_for(dataset_name).write_text(self.default_data_yaml(dataset_root), encoding="utf-8")

    def project_relative_path(self, path: str | os.PathLike[str] | Path) -> str:
        return os.path.relpath(Path(path).resolve(), self.project_root).replace("\\", "/")

    def resolve_model(self, model_name: str) -> Path:
        name = Path(model_name).name
        if name != model_name:
            raise ValueError("model_name must be a file name inside models")
        if Path(name).suffix.lower() not in {".pt", ".onnx"}:
            raise ValueError("model must end with .pt or .onnx")
        model_path = self.model_dir / name
        if not model_path.exists():
            raise FileNotFoundError(f"model not found: {name}")
        return model_path
