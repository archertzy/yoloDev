from pathlib import Path

from .config import Settings
from .image_utils import draw_detections, safe_output_name


class Detector:
    """封装 YOLO 模型加载、模型切换和图片检测。

    FastAPI 路由不直接调用 ultralytics，而是通过这个类保持推理逻辑集中。
    """

    def __init__(self, settings: Settings):
        """初始化检测器，但不立刻加载模型。

        模型会在第一次 detect_image 时懒加载，避免服务启动阶段过慢。
        """

        self.settings = settings
        self.model_path = settings.active_model_path
        self._model = None

    def activate(self, model_path: Path) -> None:
        """切换当前推理模型。

        切换后清空已加载模型，下次检测时会重新加载新模型。
        """

        self.model_path = model_path
        self._model = None

    def _load_model(self):
        """加载并缓存 YOLO 模型。

        如果模型已经加载过，直接复用；如果文件不存在则抛出异常。
        """

        if self._model is None:
            from ultralytics import YOLO

            if not self.model_path.exists():
                raise FileNotFoundError(f"model file not found: {self.model_path}")
            self._model = YOLO(str(self.model_path))
        return self._model

    def detect_image(
        self,
        image_bytes: bytes,
        filename: str,
        conf: float = 0.25,
        iou: float = 0.45,
        save_annotated: bool = True,
    ) -> dict:
        """对一张上传图片进行牛只检测并生成画框图片。

        save_annotated 为 False 时只返回坐标和原图信息，标注修正页面用它避免生成冗余画框图。
        """

        self.settings.create_dirs()
        suffix = Path(filename).suffix.lower()
        if suffix not in {".jpg", ".jpeg", ".png", ".bmp"}:
            suffix = ".jpg"

        upload_path = self.settings.uploads_dir / safe_output_name("upload", suffix)
        upload_path.write_bytes(image_bytes)

        model = self._load_model()
        results = model(str(upload_path), conf=conf, iou=iou)
        result = results[0]
        names = getattr(model, "names", {}) or {}
        detections: list[dict] = []

        if hasattr(result, "boxes") and result.boxes is not None:
            boxes = result.boxes
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            clss = boxes.cls.cpu().numpy().astype(int)
            for index, box in enumerate(xyxy):
                class_id = int(clss[index])
                label = names.get(class_id, self.settings.class_name)
                x1, y1, x2, y2 = [int(round(float(value))) for value in box]
                detections.append(
                    {
                        "label": label,
                        "confidence": round(float(confs[index]), 6),
                        "box": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
                    }
                )

        response = {
            "success": True,
            "image_id": upload_path.stem,
            "cow_count": len(detections),
            "detections": detections,
            "original_image_url": f"/outputs/uploads/{upload_path.name}",
            "model_name": self.model_path.name,
        }
        if save_annotated:
            annotated_name = safe_output_name("detect", ".jpg")
            annotated_path = self.settings.annotated_dir / annotated_name
            draw_detections(upload_path, detections, annotated_path)
            response["annotated_image_url"] = f"/outputs/annotated/{annotated_name}"
            response["image_url"] = f"/outputs/annotated/{annotated_name}"
        return response

    def detect_video(
        self,
        video_bytes: bytes,
        filename: str,
        conf: float = 0.25,
        iou: float = 0.45,
        frame_stride: int = 1,
        max_seconds: float = 30.0,
    ) -> dict:
        self.settings.create_dirs()
        suffix = Path(filename).suffix.lower()
        if suffix not in {".mp4", ".avi", ".mov", ".mkv"}:
            suffix = ".mp4"

        upload_path = self.settings.video_uploads_dir / safe_output_name("video", suffix)
        upload_path.write_bytes(video_bytes)

        import cv2

        capture = cv2.VideoCapture(str(upload_path))
        if not capture.isOpened():
            raise ValueError("failed to read uploaded video")

        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0) or 25.0
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if width <= 0 or height <= 0:
            capture.release()
            raise ValueError("invalid video size")

        max_frames = total_frames
        if max_seconds and max_seconds > 0:
            max_frames = min(total_frames or int(fps * max_seconds), int(fps * max_seconds))

        output_name = safe_output_name("video_detect", ".mp4")
        output_path = self.settings.video_annotated_dir / output_name
        output_path.parent.mkdir(parents=True, exist_ok=True)
        writer, writer_path = self._create_intermediate_video_writer(cv2, output_path, fps, (width, height))
        if not writer.isOpened():
            capture.release()
            raise ValueError("failed to create browser playable result video")

        model = self._load_model()
        names = getattr(model, "names", {}) or {}
        tracks: dict[int, dict] = {}
        frame_index = 0
        processed_frame_count = 0
        max_cow_count_in_frame = 0
        tracking_reliable = True

        frame_stride = max(1, int(frame_stride or 1))

        try:
            while True:
                if max_frames and frame_index >= max_frames:
                    break
                ok, frame = capture.read()
                if not ok:
                    break

                current_frame_ids: set[int] = set()
                if frame_index % frame_stride == 0:
                    processed_frame_count += 1
                    results = model.track(frame, conf=conf, iou=iou, persist=True, verbose=False)
                    result = results[0] if results else None

                    if result is not None and getattr(result, "boxes", None) is not None:
                        boxes = result.boxes
                        xyxy = boxes.xyxy.cpu().numpy()
                        confs = boxes.conf.cpu().numpy()
                        clss = boxes.cls.cpu().numpy().astype(int)
                        ids = boxes.id.cpu().numpy().astype(int) if getattr(boxes, "id", None) is not None else None
                        if ids is None and len(xyxy):
                            tracking_reliable = False

                        for index, box in enumerate(xyxy):
                            class_id = int(clss[index])
                            label = names.get(class_id, self.settings.class_name)
                            if class_id != self.settings.class_id and label != self.settings.class_name:
                                continue

                            track_id = int(ids[index]) if ids is not None else int(frame_index * 10000 + index)
                            confidence = round(float(confs[index]), 6)
                            x1, y1, x2, y2 = [int(round(float(value))) for value in box]
                            current_frame_ids.add(track_id)

                            track = tracks.setdefault(
                                track_id,
                                {
                                    "track_id": track_id,
                                    "label": label,
                                    "first_frame": frame_index,
                                    "last_frame": frame_index,
                                    "appear_frames": 0,
                                    "max_confidence": confidence,
                                },
                            )
                            track["last_frame"] = frame_index
                            track["appear_frames"] += 1
                            track["max_confidence"] = max(track["max_confidence"], confidence)

                            color = self._track_color(track_id)
                            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                            text = f"ID {track_id} {label} {confidence:.2f}"
                            cv2.putText(frame, text, (x1, max(22, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2)

                    max_cow_count_in_frame = max(max_cow_count_in_frame, len(current_frame_ids))

                writer.write(frame)
                frame_index += 1
        finally:
            capture.release()
            writer.release()

        self._convert_to_browser_playable_video(writer_path, output_path)

        if writer_path != output_path and writer_path.exists():
            writer_path.unlink()

        if not output_path.exists() or output_path.stat().st_size == 0:
            raise ValueError("failed to save result video")

        sorted_tracks = sorted(tracks.values(), key=lambda item: item["track_id"])
        for track in sorted_tracks:
            track["first_time"] = round(track["first_frame"] / fps, 3)
            track["last_time"] = round(track["last_frame"] / fps, 3)
            track["duration_seconds"] = round((track["last_frame"] - track["first_frame"] + 1) / fps, 3)

        return {
            "success": True,
            "video_id": upload_path.stem,
            "frame_count": frame_index,
            "processed_frame_count": processed_frame_count,
            "fps": round(fps, 3),
            "duration_seconds": round(frame_index / fps, 3),
            "unique_cow_count": len(sorted_tracks),
            "max_cow_count_in_frame": max_cow_count_in_frame,
            "tracking_reliable": tracking_reliable,
            "tracks": sorted_tracks,
            "original_video_url": f"/outputs/videos/uploads/{upload_path.name}",
            "result_video_url": f"/outputs/videos/annotated/{output_name}",
            "video_url": f"/outputs/videos/annotated/{output_name}",
            "model_name": self.model_path.name,
        }

    @staticmethod
    def _track_color(track_id: int) -> tuple[int, int, int]:
        palette = [
            (29, 132, 74),
            (194, 132, 31),
            (51, 115, 190),
            (169, 73, 155),
            (48, 156, 168),
            (210, 88, 62),
        ]
        return palette[track_id % len(palette)]

    @staticmethod
    def _create_intermediate_video_writer(cv2, output_path: Path, fps: float, size: tuple[int, int]):
        candidates = (
            ("mp4v", output_path.with_name(f"{output_path.stem}_raw.mp4")),
            ("MJPG", output_path.with_name(f"{output_path.stem}_raw.avi")),
        )
        for codec, writer_path in candidates:
            writer = cv2.VideoWriter(str(writer_path), cv2.VideoWriter_fourcc(*codec), fps, size)
            if writer.isOpened():
                return writer, writer_path
            writer.release()
        return cv2.VideoWriter(), output_path

    @staticmethod
    def _convert_to_browser_playable_video(input_path: Path, output_path: Path) -> None:
        import shutil
        import subprocess

        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            if input_path != output_path:
                input_path.replace(output_path)
            return

        temp_output = output_path.with_name(f"{output_path.stem}_h264{output_path.suffix}")
        command = [
            ffmpeg,
            "-y",
            "-i",
            str(input_path),
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "23",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-an",
            str(temp_output),
        ]
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode != 0:
            raise ValueError(f"failed to convert result video for browser playback: {result.stderr.strip()}")
        temp_output.replace(output_path)
