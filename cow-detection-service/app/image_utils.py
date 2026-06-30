import time
import uuid
from pathlib import Path


def safe_output_name(prefix: str = "detect", suffix: str = ".jpg") -> str:
    """生成不会重复的输出文件名。

    文件名包含前缀、时间戳和随机短 id，适合保存上传图片和检测结果图。
    """

    return f"{prefix}_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}{suffix}"


def draw_detections(image_path: Path, detections: list[dict], output_path: Path) -> None:
    """在图片上绘制检测框和置信度，并保存为结果图片。

    detections 的格式来自 Detector.detect_image，包含 label、confidence 和 box。
    """

    import cv2

    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError("failed to read uploaded image")

    for detection in detections:
        box = detection["box"]
        x1, y1, x2, y2 = int(box["x1"]), int(box["y1"]), int(box["x2"]), int(box["y2"])
        label = f"{detection['label']} {detection['confidence']:.2f}"
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 200, 0), 2)
        cv2.putText(image, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 0), 2)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), image):
        raise ValueError("failed to save annotated image")
