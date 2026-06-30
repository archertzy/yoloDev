import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

from .config import Settings


def write_result(result_path: Path, payload: dict[str, Any]) -> None:
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> int:
    result_path = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("train_result.json")
    try:
        options = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
        species_name = os.getenv("DETECTION_SPECIES", "cow")
        run_name = sys.argv[3] if len(sys.argv) > 3 else f"{species_name}_train_{time.strftime('%Y%m%d_%H%M%S')}"

        from ultralytics import YOLO

        settings = Settings.for_species(species_name)
        settings.create_dirs()

        epochs = int(options.get("epochs", 20))
        batch = int(options.get("batch", 4))
        imgsz = int(options.get("imgsz", 640))
        device = str(options.get("device", settings.default_device))
        dataset_name = str(options.get("dataset_name") or "default")
        model_name = str(options.get("model_name") or settings.active_model_name)

        model_path = settings.resolve_model(model_name)
        data_yaml_path = settings.data_yaml_path_for(dataset_name)
        if not data_yaml_path.exists():
            settings.create_dataset_dirs(dataset_name)

        model = YOLO(settings.project_relative_path(model_path))
        results = model.train(
            data=settings.project_relative_path(data_yaml_path),
            epochs=epochs,
            batch=batch,
            imgsz=imgsz,
            device=device,
            project=settings.project_relative_path(settings.train_runs_dir),
            name=run_name,
            exist_ok=False,
        )

        save_dir = Path(getattr(results, "save_dir", settings.train_runs_dir / run_name))
        best_model = save_dir / "weights" / "best.pt"
        activated_model = None
        if best_model.exists():
            activated_model = f"{settings.class_name}_{time.strftime('%Y%m%d_%H%M%S')}.pt"
            shutil.copy2(best_model, settings.model_dir / activated_model)

        write_result(
            result_path,
            {
                "state": "succeeded",
                "message": "training completed",
                "last_model": activated_model,
                "save_dir": str(save_dir),
            },
        )
        return 0
    except Exception as exc:
        write_result(result_path, {"state": "failed", "message": str(exc)})
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
