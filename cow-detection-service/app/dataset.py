import re
import struct
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .config import Settings


@dataclass(frozen=True)
class DetectionLabel:
    """表示一条人工确认后的检测框标注。

    label 当前只支持 cow；box 使用像素坐标 x1/y1/x2/y2。
    """

    label: str
    box: dict


@dataclass(frozen=True)
class SavedSample:
    """保存标注样本后的结果信息。

    image_path 和 label_path 用于告诉调用方原图和 YOLO 标签保存在哪里。
    """

    image_path: Path
    label_path: Path
    width: int
    height: int
    labels_written: int


def _clip(value: float, minimum: float, maximum: float) -> float:
    """把数值限制在指定范围内，用于防止坐标超出图片边界。"""

    return max(minimum, min(maximum, value))


def xyxy_to_yolo(box: dict, image_width: int, image_height: int) -> tuple[float, float, float, float]:
    """把像素坐标 x1/y1/x2/y2 转成 YOLO 归一化坐标。

    输入示例：{"x1": 120, "y1": 80, "x2": 420, "y2": 360}
    输出顺序：x_center, y_center, width, height，数值范围通常是 0 到 1。
    """

    if image_width <= 0 or image_height <= 0:
        raise ValueError("image dimensions must be positive")

    x1 = _clip(float(box["x1"]), 0, image_width)
    y1 = _clip(float(box["y1"]), 0, image_height)
    x2 = _clip(float(box["x2"]), 0, image_width)
    y2 = _clip(float(box["y2"]), 0, image_height)

    left, right = sorted((x1, x2))
    top, bottom = sorted((y1, y2))
    width = right - left
    height = bottom - top
    if width <= 0 or height <= 0:
        raise ValueError("box must have positive area")

    x_center = (left + width / 2) / image_width
    y_center = (top + height / 2) / image_height
    return (round(x_center, 6), round(y_center, 6), round(width / image_width, 6), round(height / image_height, 6))


def format_yolo_label(class_id: int, yolo_box: tuple[float, float, float, float]) -> str:
    """把类别 id 和 YOLO 坐标格式化成 .txt 标签文件的一行。"""

    x_center, y_center, width, height = yolo_box
    return f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}"


def get_image_size(image_bytes: bytes) -> tuple[int, int]:
    """从 PNG 或 JPEG 二进制内容中读取图片宽高。

    上传标注数据时需要图片宽高，才能把像素框转换为 YOLO 归一化坐标。
    """

    if image_bytes.startswith(b"\x89PNG\r\n\x1a\n") and len(image_bytes) >= 24:
        return struct.unpack(">II", image_bytes[16:24])

    if image_bytes.startswith(b"\xff\xd8"):
        index = 2
        while index < len(image_bytes):
            while index < len(image_bytes) and image_bytes[index] == 0xFF:
                index += 1
            marker = image_bytes[index] if index < len(image_bytes) else None
            index += 1
            if marker in {0xC0, 0xC2} and index + 7 <= len(image_bytes):
                segment_length = struct.unpack(">H", image_bytes[index:index + 2])[0]
                if segment_length >= 7:
                    height, width = struct.unpack(">HH", image_bytes[index + 3:index + 7])
                    return width, height
            if index + 2 > len(image_bytes):
                break
            segment_length = struct.unpack(">H", image_bytes[index:index + 2])[0]
            index += segment_length

    raise ValueError("unsupported image format; use PNG or JPEG")


def _safe_stem(filename: str) -> str:
    """把上传文件名的主文件名清洗成安全的英文数字下划线形式。"""

    stem = Path(filename).stem or "image"
    return re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_") or "image"


def _safe_suffix(filename: str) -> str:
    """返回允许保存的图片扩展名，不支持的扩展名统一按 .jpg 保存。"""

    suffix = Path(filename).suffix.lower()
    return suffix if suffix in {".jpg", ".jpeg", ".png"} else ".jpg"


def save_labeled_sample(
    settings: Settings,
    image_bytes: bytes,
    filename: str,
    detections: Iterable[DetectionLabel],
    split: str = "train",
    dataset_name: str = "default",
) -> SavedSample:
    """保存原始图片和对应 YOLO 标签文件。

    调用场景：/dataset/upload-labeled 接收人工确认后的框坐标后调用。
    split 可选 train 或 val，分别写入训练集或验证集。
    """

    if split not in {"train", "val"}:
        raise ValueError("split must be train or val")

    dataset_name = settings.safe_dataset_name(dataset_name)
    if dataset_name == "default":
        settings.create_dirs()
    else:
        settings.create_dataset_dirs(dataset_name)
    width, height = get_image_size(image_bytes)
    unique_name = f"{int(time.time())}_{uuid.uuid4().hex[:8]}_{_safe_stem(filename)}"
    image_path = settings.image_split_dir_for(dataset_name, split) / f"{unique_name}{_safe_suffix(filename)}"
    label_path = settings.label_split_dir_for(dataset_name, split) / f"{unique_name}.txt"

    lines: list[str] = []
    for detection in detections:
        if detection.label != settings.class_name:
            raise ValueError(f"unsupported label: {detection.label}")
        yolo_box = xyxy_to_yolo(detection.box, width, height)
        lines.append(format_yolo_label(settings.class_id, yolo_box))

    image_path.write_bytes(image_bytes)
    label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return SavedSample(image_path=image_path, label_path=label_path, width=width, height=height, labels_written=len(lines))


def find_uploaded_image(settings: Settings, image_id: str) -> Path:
    """根据 image_id 查找 outputs/uploads 里的原始上传图片。

    image_id 对应上传文件的 stem，例如 upload_20260605_xxxx。
    """

    safe_id = Path(image_id).name
    if safe_id != image_id or not safe_id:
        raise ValueError("invalid image_id")

    for path in settings.uploads_dir.glob(f"{safe_id}.*"):
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
            return path
    raise FileNotFoundError(f"uploaded image not found: {image_id}")


def save_annotation_for_uploaded_image(
    settings: Settings,
    image_id: str,
    detections: Iterable[DetectionLabel],
    split: str = "train",
    dataset_name: str = "default",
) -> SavedSample:
    """把某张已上传原图的人工修正框保存成训练样本。

    标注修正页面会先调用 /detect/image 生成 image_id，再调用 /annotation/save 保存。
    """

    uploaded_image = find_uploaded_image(settings, image_id)
    return save_labeled_sample(
        settings,
        uploaded_image.read_bytes(),
        uploaded_image.name,
        detections,
        split=split,
        dataset_name=dataset_name,
    )
