import json
import shutil
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .auth import AuthService
from .config import Settings
from .dataset import DetectionLabel, save_annotation_for_uploaded_image, save_labeled_sample
from .detector import Detector
from .schemas import (
    ActivateModelRequest,
    AdminUserCreateRequest,
    AdminUserResetPasswordRequest,
    AdminUserStatusRequest,
    AnnotationSaveRequest,
    DatasetCreateRequest,
    DatasetRenameRequest,
    DetectionInput,
    ImportSamplesRequest,
    LoginRequest,
    RenameModelRequest,
    TrainStartRequest,
)
from .trainer import TrainingManager

settings = Settings()
settings.create_dirs()
detector = Detector(settings)
trainer = TrainingManager(settings)
sheep_settings = Settings.for_species("sheep")
sheep_settings.create_dirs()
sheep_detector = Detector(sheep_settings)
sheep_trainer = TrainingManager(sheep_settings)
training_model_name = settings.active_model_name
sheep_training_model_name = sheep_settings.active_model_name
auth_service = AuthService(settings)

app = FastAPI(title="Cow Detection Service", version="0.1.0")
app.mount("/static", StaticFiles(directory=settings.project_root / "app" / "static"), name="static")


def _model_to_dict(model) -> dict:
    """兼容 Pydantic v1/v2，把请求模型转换成普通 dict。"""

    if hasattr(model, "model_dump"):
        return model.model_dump()
    return model.dict()


def current_admin(authorization: str | None = Header(default=None)) -> dict:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="missing token")
    token = authorization.removeprefix("Bearer ").strip()
    try:
        return auth_service.authenticate_token(token)
    except ValueError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc


def _prefix_output_urls(payload: dict, prefix: str) -> dict:
    if not prefix:
        return payload
    updated = dict(payload)
    for key, value in list(updated.items()):
        if key.endswith("_url") and isinstance(value, str) and value.startswith("/") and not value.startswith(prefix):
            updated[key] = f"{prefix}{value}"
    return updated


def _dataset_status_for(runtime_settings: Settings) -> dict:
    def count_files(split: str, folder: str, suffixes: set[str]) -> int:
        path = runtime_settings.image_split_dir(split) if folder == "images" else runtime_settings.label_split_dir(split)
        if not path.exists():
            return 0
        return sum(1 for item in path.iterdir() if item.is_file() and item.suffix.lower() in suffixes)

    image_suffixes = {".jpg", ".jpeg", ".png", ".bmp"}
    label_suffixes = {".txt"}
    return {
        "success": True,
        "species": runtime_settings.class_name,
        "train": {
            "images": count_files("train", "images", image_suffixes),
            "labels": count_files("train", "labels", label_suffixes),
        },
        "val": {
            "images": count_files("val", "images", image_suffixes),
            "labels": count_files("val", "labels", label_suffixes),
        },
        "data_yaml": str(runtime_settings.data_yaml_path),
    }


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
LABEL_SUFFIXES = {".txt"}


def _list_models_for(runtime_settings: Settings, runtime_detector: Detector, runtime_training_model: str | None = None) -> dict:
    models = sorted(path.name for path in runtime_settings.model_dir.glob("*") if path.suffix.lower() in {".pt", ".onnx"})
    return {
        "success": True,
        "active_model": runtime_detector.model_path.name,
        "training_model": runtime_training_model or runtime_detector.model_path.name,
        "models": models,
    }


def _activate_model_for(request: ActivateModelRequest, runtime_settings: Settings, runtime_detector: Detector) -> dict:
    try:
        model_path = runtime_settings.resolve_model(request.model_name)
        runtime_settings.active_model_name = model_path.name
        runtime_detector.activate(model_path)
        return {"success": True, "active_model": model_path.name}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _count_files(path: Path, suffixes: set[str]) -> int:
    if not path.exists():
        return 0
    return sum(1 for item in path.iterdir() if item.is_file() and item.suffix.lower() in suffixes)


def _dataset_summary(runtime_settings: Settings, dataset_name: str) -> dict:
    name = runtime_settings.safe_dataset_name(dataset_name)
    root = runtime_settings.dataset_root_for(name)
    return {
        "name": name,
        "path": str(root),
        "exists": root.exists(),
        "train": {
            "images": _count_files(runtime_settings.image_split_dir_for(name, "train"), IMAGE_SUFFIXES),
            "labels": _count_files(runtime_settings.label_split_dir_for(name, "train"), LABEL_SUFFIXES),
        },
        "val": {
            "images": _count_files(runtime_settings.image_split_dir_for(name, "val"), IMAGE_SUFFIXES),
            "labels": _count_files(runtime_settings.label_split_dir_for(name, "val"), LABEL_SUFFIXES),
        },
        "test": {
            "images": _count_files(runtime_settings.image_split_dir_for(name, "test"), IMAGE_SUFFIXES),
            "labels": _count_files(runtime_settings.label_split_dir_for(name, "test"), LABEL_SUFFIXES),
        },
        "data_yaml": str(runtime_settings.data_yaml_path_for(name)),
    }


def _list_datasets_for(runtime_settings: Settings) -> dict:
    runtime_settings.create_dirs()
    names = ["default"]
    if runtime_settings.datasets_dir.exists():
        names.extend(sorted(item.name for item in runtime_settings.datasets_dir.iterdir() if item.is_dir()))
    return {"success": True, "datasets": [_dataset_summary(runtime_settings, name) for name in names]}


def _create_dataset_for(runtime_settings: Settings, request: DatasetCreateRequest) -> dict:
    name = runtime_settings.safe_dataset_name(request.name)
    if name == "default":
        raise ValueError("default dataset already exists")
    root = runtime_settings.dataset_root_for(name)
    if root.exists():
        raise FileExistsError(f"dataset already exists: {name}")
    runtime_settings.create_dataset_dirs(name)
    return {"success": True, "dataset": _dataset_summary(runtime_settings, name)}


def _rename_dataset_for(runtime_settings: Settings, request: DatasetRenameRequest) -> dict:
    old_name = runtime_settings.safe_dataset_name(request.old_name)
    new_name = runtime_settings.safe_dataset_name(request.new_name)
    if old_name == "default" or new_name == "default":
        raise ValueError("default dataset cannot be renamed")
    old_root = runtime_settings.dataset_root_for(old_name)
    new_root = runtime_settings.dataset_root_for(new_name)
    if not old_root.exists():
        raise FileNotFoundError(f"dataset not found: {old_name}")
    if new_root.exists():
        raise FileExistsError(f"dataset already exists: {new_name}")
    old_root.rename(new_root)
    runtime_settings.write_data_yaml_for(new_name)
    return {"success": True, "dataset": _dataset_summary(runtime_settings, new_name)}


def _line_count(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def _safe_filename(filename: str) -> str:
    name = Path(filename).name
    if name != filename or not name:
        raise ValueError("invalid filename")
    return name


def _list_samples_for(runtime_settings: Settings, dataset_name: str, split: str) -> dict:
    name = runtime_settings.safe_dataset_name(dataset_name)
    split_name = runtime_settings._dataset_split_name(split)
    image_dir = runtime_settings.image_split_dir_for(name, split)
    label_dir = runtime_settings.label_split_dir_for(name, split)
    url_prefix = "" if runtime_settings.species_name == "cow" else f"/{runtime_settings.species_name}"
    samples = []
    if image_dir.exists():
        for image_path in sorted(item for item in image_dir.iterdir() if item.is_file() and item.suffix.lower() in IMAGE_SUFFIXES):
            label_path = label_dir / f"{image_path.stem}.txt"
            samples.append(
                {
                    "filename": image_path.name,
                    "stem": image_path.stem,
                    "split": split_name,
                    "has_label": label_path.exists(),
                    "box_count": _line_count(label_path),
                    "image_url": f"{url_prefix}/dataset-files/{name}/{split_name}/images/{image_path.name}",
                }
            )
    return {"success": True, "dataset": name, "split": split_name, "samples": samples}


def _next_available_path(path: Path) -> Path:
    if not path.exists():
        return path
    for index in range(1, 10000):
        candidate = path.with_name(f"{path.stem}_{index}{path.suffix}")
        if not candidate.exists():
            return candidate
    raise RuntimeError("too many duplicate filenames")


def _import_samples_for(runtime_settings: Settings, target_dataset: str, request: ImportSamplesRequest) -> dict:
    source_name = runtime_settings.safe_dataset_name(request.source_dataset)
    target_name = runtime_settings.safe_dataset_name(target_dataset)
    copied = 0
    missing_labels = []
    target_image_dir = runtime_settings.image_split_dir_for(target_name, request.target_split)
    target_label_dir = runtime_settings.label_split_dir_for(target_name, request.target_split)
    if not runtime_settings.dataset_root_for(target_name).exists():
        raise FileNotFoundError(f"dataset not found: {target_name}")
    target_image_dir.mkdir(parents=True, exist_ok=True)
    target_label_dir.mkdir(parents=True, exist_ok=True)

    for raw_name in request.filenames:
        filename = _safe_filename(raw_name)
        source_image = runtime_settings.image_split_dir_for(source_name, request.source_split) / filename
        if not source_image.exists() or source_image.suffix.lower() not in IMAGE_SUFFIXES:
            raise FileNotFoundError(f"image not found: {filename}")
        source_label = runtime_settings.label_split_dir_for(source_name, request.source_split) / f"{source_image.stem}.txt"
        target_image = _next_available_path(target_image_dir / source_image.name)
        target_label = target_label_dir / f"{target_image.stem}.txt"
        shutil.copy2(source_image, target_image)
        if source_label.exists():
            shutil.copy2(source_label, target_label)
        else:
            missing_labels.append(filename)
        copied += 1

    runtime_settings.write_data_yaml_for(target_name)
    return {"success": True, "copied": copied, "missing_labels": missing_labels}


def _rename_model_for(request: RenameModelRequest, runtime_settings: Settings, runtime_detector: Detector) -> dict:
    old_path = runtime_settings.resolve_model(request.old_name)
    new_name = Path(request.new_name).name
    if new_name != request.new_name:
        raise ValueError("new_name must be a file name inside models")
    if Path(new_name).suffix.lower() not in {".pt", ".onnx"}:
        raise ValueError("model must end with .pt or .onnx")
    new_path = runtime_settings.model_dir / new_name
    if new_path.exists():
        raise FileExistsError(f"model already exists: {new_name}")
    old_path.rename(new_path)
    if runtime_detector.model_path.name == request.old_name:
        runtime_settings.active_model_name = new_name
        runtime_detector.activate(new_path)
    return {"success": True, "model_name": new_name}


def _set_training_model_for(request: ActivateModelRequest, runtime_settings: Settings) -> dict:
    model_path = runtime_settings.resolve_model(request.model_name)
    return {"success": True, "training_model": model_path.name}


async def _detect_image_for(
    runtime_detector: Detector,
    image: UploadFile,
    conf: float,
    iou: float,
    save_annotated: bool = True,
    url_prefix: str = "",
) -> dict:
    image_bytes = await image.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="empty image")
    result = runtime_detector.detect_image(
        image_bytes,
        image.filename or "upload.jpg",
        conf=conf,
        iou=iou,
        save_annotated=save_annotated,
    )
    return _prefix_output_urls(result, url_prefix)


async def _upload_labeled_for(
    runtime_settings: Settings,
    image: UploadFile,
    detections: str,
    split: str,
    dataset_name: str = "default",
) -> dict:
    raw = json.loads(detections)
    items = raw.get("detections", raw) if isinstance(raw, dict) else raw
    parsed = [DetectionInput(**item) for item in items]
    labels = [DetectionLabel(label=item.label, box=_model_to_dict(item.box)) for item in parsed]
    saved = save_labeled_sample(
        runtime_settings,
        await image.read(),
        image.filename or "upload.jpg",
        labels,
        split=split,
        dataset_name=dataset_name,
    )
    return {
        "success": True,
        "image_path": str(saved.image_path),
        "label_path": str(saved.label_path),
        "width": saved.width,
        "height": saved.height,
        "labels_written": saved.labels_written,
    }


def _save_annotation_for(runtime_settings: Settings, request: AnnotationSaveRequest) -> dict:
    labels = [DetectionLabel(label=item.label, box=_model_to_dict(item.box)) for item in request.detections]
    saved = save_annotation_for_uploaded_image(
        runtime_settings,
        request.image_id,
        labels,
        split=request.split,
        dataset_name=request.dataset_name,
    )
    return {
        "success": True,
        "image_path": str(saved.image_path),
        "label_path": str(saved.label_path),
        "width": saved.width,
        "height": saved.height,
        "labels_written": saved.labels_written,
    }


def _serve_named_file(base_dir: Path, filename: str, media_type: str | None = None, missing_message: str = "file not found"):
    safe_name = Path(filename).name
    if safe_name != filename:
        raise HTTPException(status_code=400, detail="invalid filename")
    path = base_dir / safe_name
    if not path.exists():
        raise HTTPException(status_code=404, detail=missing_message)
    return FileResponse(path, media_type=media_type)


@app.get("/health")
def health() -> dict:
    """健康检查接口。

    用于确认服务已启动，并返回当前默认模型名。
    """

    return {"success": True, "active_model": settings.active_model_name}


@app.post("/auth/login")
def login(request: LoginRequest) -> dict:
    try:
        return {"success": True, **auth_service.login(request.username, request.password)}
    except ValueError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc


@app.get("/auth/me")
def me(user: dict = Depends(current_admin)) -> dict:
    return {"success": True, "user": user}


@app.post("/auth/logout")
def logout() -> dict:
    return {"success": True}


@app.get("/admin/users")
def list_admin_users(user: dict = Depends(current_admin)) -> dict:
    return {"success": True, "users": auth_service.list_users()}


@app.post("/admin/users")
def create_admin_user(request: AdminUserCreateRequest, user: dict = Depends(current_admin)) -> dict:
    try:
        created = auth_service.create_user(request.username, request.password, request.nickname, request.role)
        return {"success": True, "user": created}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/admin/users/{user_id}/status")
def update_admin_user_status(
    user_id: int,
    request: AdminUserStatusRequest,
    user: dict = Depends(current_admin),
) -> dict:
    try:
        updated = auth_service.update_status(user_id, request.status)
        return {"success": True, "user": updated}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/admin/users/{user_id}/reset-password")
def reset_admin_user_password(
    user_id: int,
    request: AdminUserResetPasswordRequest,
    user: dict = Depends(current_admin),
) -> dict:
    try:
        updated = auth_service.reset_password(user_id, request.password)
        return {"success": True, "user": updated}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/web")
def web_page():
    """返回浏览器可视化检测测试页面。"""

    return FileResponse(settings.project_root / "app" / "static" / "web.html")


@app.get("/train-web")
def train_web_page():
    """返回浏览器可视化训练测试页面。"""

    return FileResponse(settings.project_root / "app" / "static" / "train-web.html")


@app.get("/annotate")
def annotate_page():
    """返回浏览器标注修正页面。"""

    return FileResponse(settings.project_root / "app" / "static" / "annotate.html")


@app.get("/admin")
def admin_page():
    """返回统一后台工作台页面。"""

    return FileResponse(settings.project_root / "app" / "static" / "admin.html")


@app.post("/detect/image")
async def detect_image(
    image: UploadFile = File(...),
    conf: float = Form(0.25),
    iou: float = Form(0.45),
) -> dict:
    """接收图片并返回牛只检测结果。

    Spring Boot 和 /web 页面都会调用这个接口。上传字段名必须是 image。
    """

    image_bytes = await image.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="empty image")
    try:
        return detector.detect_image(image_bytes, image.filename or "upload.jpg", conf=conf, iou=iou)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/detect/video")
async def detect_video(
    video: UploadFile = File(...),
    conf: float = Form(0.25),
    iou: float = Form(0.45),
    frame_stride: int = Form(1),
    max_seconds: float = Form(30.0),
) -> dict:
    """接收短视频并返回牛只追踪统计和带框结果视频。"""

    video_bytes = await video.read()
    if not video_bytes:
        raise HTTPException(status_code=400, detail="empty video")
    try:
        return detector.detect_video(
            video_bytes,
            video.filename or "upload.mp4",
            conf=conf,
            iou=iou,
            frame_stride=frame_stride,
            max_seconds=max_seconds,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/annotation/detect")
async def annotation_detect(
    image: UploadFile = File(...),
    conf: float = Form(0.25),
    iou: float = Form(0.45),
) -> dict:
    """标注修正页面专用检测接口。

    只保存原图并返回坐标，不生成 outputs/annotated 下的带框展示图。
    """

    image_bytes = await image.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="empty image")
    try:
        return detector.detect_image(image_bytes, image.filename or "upload.jpg", conf=conf, iou=iou, save_annotated=False)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/dataset/upload-labeled")
async def upload_labeled(
    image: UploadFile = File(...),
    detections: str = Form(...),
    split: str = Form("train"),
    dataset_name: str = Form("default"),
) -> dict:
    """保存人工确认后的原始图片和标注框。

    detections 是 JSON 字符串，服务会把像素坐标转换为训练标注文本格式。
    """

    try:
        return await _upload_labeled_for(settings, image, detections, split, dataset_name)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/annotation/save")
def save_annotation(request: AnnotationSaveRequest) -> dict:
    """保存标注修正页面提交的最终牛框。

    这个接口不需要 Java 调用，主要给 Python 后台标注页面使用。
    """

    try:
        return _save_annotation_for(settings, request)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/dataset/status")
def dataset_status() -> dict:
    """返回当前数据集中 train/val 图片和标签数量。

    训练测试页面用它判断数据是否已经准备好。
    """

    def count_files(split: str, folder: str, suffixes: set[str]) -> int:
        path = settings.image_split_dir(split) if folder == "images" else settings.label_split_dir(split)
        if not path.exists():
            return 0
        return sum(1 for item in path.iterdir() if item.is_file() and item.suffix.lower() in suffixes)

    image_suffixes = {".jpg", ".jpeg", ".png", ".bmp"}
    label_suffixes = {".txt"}
    return {
        "success": True,
        "train": {
            "images": count_files("train", "images", image_suffixes),
            "labels": count_files("train", "labels", label_suffixes),
        },
        "val": {
            "images": count_files("val", "images", image_suffixes),
            "labels": count_files("val", "labels", label_suffixes),
        },
        "data_yaml": str(settings.data_yaml_path),
    }


@app.get("/datasets")
def list_datasets() -> dict:
    return _list_datasets_for(settings)


@app.post("/datasets")
def create_dataset(request: DatasetCreateRequest) -> dict:
    try:
        return _create_dataset_for(settings, request)
    except FileExistsError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/datasets/rename")
def rename_dataset(request: DatasetRenameRequest) -> dict:
    try:
        return _rename_dataset_for(settings, request)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileExistsError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/datasets/{dataset_name}/samples")
def list_samples(dataset_name: str, split: str = "train") -> dict:
    try:
        return _list_samples_for(settings, dataset_name, split)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/datasets/{dataset_name}/import-samples")
def import_samples(dataset_name: str, request: ImportSamplesRequest) -> dict:
    try:
        return _import_samples_for(settings, dataset_name, request)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/train/start")
def train_start(request: TrainStartRequest) -> dict:
    """启动继续训练任务。

    训练在后台线程运行；如果已有训练任务运行，返回 409。
    """

    options = _model_to_dict(request)
    options["model_name"] = options.get("model_name") or training_model_name
    accepted = trainer.start(options)
    if not accepted:
        raise HTTPException(status_code=409, detail="training is already running")
    return {"success": True, "status": trainer.status()}


@app.post("/train/stop")
def train_stop() -> dict:
    """终止当前后台训练任务。"""

    stopped = trainer.stop()
    if not stopped:
        raise HTTPException(status_code=409, detail="no running training task")
    return {"success": True, "status": trainer.status()}


@app.get("/train/status")
def train_status() -> dict:
    """查询当前训练任务状态。"""

    return {"success": True, "status": trainer.status()}


@app.get("/sheep/health")
def sheep_health() -> dict:
    return {"success": True, "active_model": sheep_settings.active_model_name}


@app.get("/sheep/web")
def sheep_web_page():
    return FileResponse(settings.project_root / "app" / "static" / "web.html")


@app.get("/sheep/annotate")
def sheep_annotate_page():
    return FileResponse(settings.project_root / "app" / "static" / "annotate.html")


@app.post("/sheep/detect/image")
async def sheep_detect_image(
    image: UploadFile = File(...),
    conf: float = Form(0.25),
    iou: float = Form(0.45),
) -> dict:
    image_bytes = await image.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="empty image")
    try:
        result = sheep_detector.detect_image(image_bytes, image.filename or "upload.jpg", conf=conf, iou=iou)
        return _prefix_output_urls(result, "/sheep")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/sheep/annotation/detect")
async def sheep_annotation_detect(
    image: UploadFile = File(...),
    conf: float = Form(0.25),
    iou: float = Form(0.45),
) -> dict:
    try:
        return await _detect_image_for(sheep_detector, image, conf, iou, save_annotated=False, url_prefix="/sheep")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/sheep/dataset/upload-labeled")
async def sheep_upload_labeled(
    image: UploadFile = File(...),
    detections: str = Form(...),
    split: str = Form("train"),
    dataset_name: str = Form("default"),
) -> dict:
    try:
        return await _upload_labeled_for(sheep_settings, image, detections, split, dataset_name)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/sheep/annotation/save")
def sheep_save_annotation(request: AnnotationSaveRequest) -> dict:
    try:
        return _save_annotation_for(sheep_settings, request)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/sheep/detect/video")
async def sheep_detect_video(
    video: UploadFile = File(...),
    conf: float = Form(0.25),
    iou: float = Form(0.45),
    frame_stride: int = Form(1),
    max_seconds: float = Form(30.0),
) -> dict:
    video_bytes = await video.read()
    if not video_bytes:
        raise HTTPException(status_code=400, detail="empty video")
    try:
        result = sheep_detector.detect_video(
            video_bytes,
            video.filename or "upload.mp4",
            conf=conf,
            iou=iou,
            frame_stride=frame_stride,
            max_seconds=max_seconds,
        )
        return _prefix_output_urls(result, "/sheep")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/sheep/dataset/status")
def sheep_dataset_status() -> dict:
    return _dataset_status_for(sheep_settings)


@app.get("/sheep/datasets")
def sheep_list_datasets() -> dict:
    return _list_datasets_for(sheep_settings)


@app.post("/sheep/datasets")
def sheep_create_dataset(request: DatasetCreateRequest) -> dict:
    try:
        return _create_dataset_for(sheep_settings, request)
    except FileExistsError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/sheep/datasets/rename")
def sheep_rename_dataset(request: DatasetRenameRequest) -> dict:
    try:
        return _rename_dataset_for(sheep_settings, request)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileExistsError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/sheep/datasets/{dataset_name}/samples")
def sheep_list_samples(dataset_name: str, split: str = "train") -> dict:
    try:
        return _list_samples_for(sheep_settings, dataset_name, split)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/sheep/datasets/{dataset_name}/import-samples")
def sheep_import_samples(dataset_name: str, request: ImportSamplesRequest) -> dict:
    try:
        return _import_samples_for(sheep_settings, dataset_name, request)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/sheep/train/start")
def sheep_train_start(request: TrainStartRequest) -> dict:
    options = _model_to_dict(request)
    options["model_name"] = options.get("model_name") or sheep_training_model_name
    accepted = sheep_trainer.start(options)
    if not accepted:
        raise HTTPException(status_code=409, detail="training is already running")
    return {"success": True, "status": sheep_trainer.status()}


@app.post("/sheep/train/stop")
def sheep_train_stop() -> dict:
    stopped = sheep_trainer.stop()
    if not stopped:
        raise HTTPException(status_code=409, detail="no running training task")
    return {"success": True, "status": sheep_trainer.status()}


@app.get("/sheep/train/status")
def sheep_train_status() -> dict:
    return {"success": True, "status": sheep_trainer.status()}


@app.get("/sheep/models")
def sheep_list_models() -> dict:
    return _list_models_for(sheep_settings, sheep_detector, sheep_training_model_name)


@app.post("/sheep/models/activate")
def sheep_activate_model(request: ActivateModelRequest) -> dict:
    return _activate_model_for(request, sheep_settings, sheep_detector)


@app.post("/sheep/models/rename")
def sheep_rename_model(request: RenameModelRequest) -> dict:
    global sheep_training_model_name
    try:
        old_name = request.old_name
        result = _rename_model_for(request, sheep_settings, sheep_detector)
        if sheep_training_model_name == old_name:
            sheep_training_model_name = result["model_name"]
        return result
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileExistsError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/sheep/models/training-base")
def sheep_set_training_model(request: ActivateModelRequest) -> dict:
    global sheep_training_model_name
    try:
        result = _set_training_model_for(request, sheep_settings)
        sheep_training_model_name = result["training_model"]
        return result
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/models")
def list_models() -> dict:
    """列出 models 目录下可用的 .pt 和 .onnx 模型。"""

    return _list_models_for(settings, detector, training_model_name)


@app.post("/models/activate")
def activate_model(request: ActivateModelRequest) -> dict:
    """切换当前推理模型。

    只允许切换 models 目录下已存在的 .pt 或 .onnx 文件。
    """

    try:
        model_path = settings.resolve_model(request.model_name)
        settings.active_model_name = model_path.name
        detector.activate(model_path)
        return {"success": True, "active_model": model_path.name}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/models/rename")
def rename_model(request: RenameModelRequest) -> dict:
    global training_model_name
    try:
        old_name = request.old_name
        result = _rename_model_for(request, settings, detector)
        if training_model_name == old_name:
            training_model_name = result["model_name"]
        return result
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileExistsError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/models/training-base")
def set_training_model(request: ActivateModelRequest) -> dict:
    global training_model_name
    try:
        result = _set_training_model_for(request, settings)
        training_model_name = result["training_model"]
        return result
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/outputs/annotated/{filename}")
def annotated_image(filename: str):
    """返回检测后画好框的图片文件。

    filename 只能是文件名，不能包含路径，避免访问 outputs 之外的文件。
    """

    safe_name = Path(filename).name
    if safe_name != filename:
        raise HTTPException(status_code=400, detail="invalid filename")
    path = settings.annotated_dir / safe_name
    if not path.exists():
        raise HTTPException(status_code=404, detail="image not found")
    return FileResponse(path)


@app.get("/outputs/uploads/{filename}")
def uploaded_image(filename: str):
    """返回检测接口保存的原始上传图片，供标注修正页面加载。"""

    safe_name = Path(filename).name
    if safe_name != filename:
        raise HTTPException(status_code=400, detail="invalid filename")
    path = settings.uploads_dir / safe_name
    if not path.exists():
        raise HTTPException(status_code=404, detail="image not found")
    return FileResponse(path)


@app.get("/outputs/videos/uploads/{filename}")
def uploaded_video(filename: str):
    """返回检测接口保存的原始上传视频。"""

    safe_name = Path(filename).name
    if safe_name != filename:
        raise HTTPException(status_code=400, detail="invalid filename")
    path = settings.video_uploads_dir / safe_name
    if not path.exists():
        raise HTTPException(status_code=404, detail="video not found")
    return FileResponse(path, media_type="video/mp4")


@app.get("/outputs/videos/annotated/{filename}")
def annotated_video(filename: str):
    """返回视频检测后生成的带框追踪结果视频。"""

    safe_name = Path(filename).name
    if safe_name != filename:
        raise HTTPException(status_code=400, detail="invalid filename")
    path = settings.video_annotated_dir / safe_name
    if not path.exists():
        raise HTTPException(status_code=404, detail="video not found")
    return FileResponse(path, media_type="video/mp4")


@app.get("/dataset-files/{dataset_name}/{split}/images/{filename}")
def dataset_image_file(dataset_name: str, split: str, filename: str):
    try:
        safe_name = _safe_filename(filename)
        path = settings.image_split_dir_for(dataset_name, split) / safe_name
        if not path.exists() or path.suffix.lower() not in IMAGE_SUFFIXES:
            raise HTTPException(status_code=404, detail="image not found")
        return FileResponse(path)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/sheep/outputs/annotated/{filename}")
def sheep_annotated_image(filename: str):
    return _serve_named_file(sheep_settings.annotated_dir, filename, missing_message="image not found")


@app.get("/sheep/outputs/uploads/{filename}")
def sheep_uploaded_image(filename: str):
    return _serve_named_file(sheep_settings.uploads_dir, filename, missing_message="image not found")


@app.get("/sheep/outputs/videos/uploads/{filename}")
def sheep_uploaded_video(filename: str):
    return _serve_named_file(sheep_settings.video_uploads_dir, filename, media_type="video/mp4", missing_message="video not found")


@app.get("/sheep/outputs/videos/annotated/{filename}")
def sheep_annotated_video(filename: str):
    return _serve_named_file(sheep_settings.video_annotated_dir, filename, media_type="video/mp4", missing_message="video not found")


@app.get("/sheep/dataset-files/{dataset_name}/{split}/images/{filename}")
def sheep_dataset_image_file(dataset_name: str, split: str, filename: str):
    try:
        safe_name = _safe_filename(filename)
        path = sheep_settings.image_split_dir_for(dataset_name, split) / safe_name
        if not path.exists() or path.suffix.lower() not in IMAGE_SUFFIXES:
            raise HTTPException(status_code=404, detail="image not found")
        return FileResponse(path)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
