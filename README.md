# 牛羊 YOLO 检测服务

基于 FastAPI 和 Ultralytics YOLO 的图片/视频检测服务。项目同时支持牛类和羊类检测，主要给 Java 后端或管理端调用，返回结构化 JSON，并保存原图、画框图片和画框视频。

## 1. 项目目录

```text
.
  cow-detection-service        Python FastAPI 服务代码
  data                         牛/羊模型、数据集、运行输出
```

Python 服务核心目录：

```text
cow-detection-service
  app
    main.py          FastAPI 入口和 HTTP 接口
    config.py        路径、模型、数据集、环境变量配置
    config.yaml      默认配置
    detector.py      YOLO 模型加载、图片检测、视频检测
    dataset.py       标注数据保存和 YOLO 标签转换
    trainer.py       后台训练任务管理
    auth.py          登录、JWT、管理员账号
    schemas.py       请求参数模型
    static           内置管理/检测/标注页面
  tests              单元测试
  requirements.txt   Python 依赖
  README.md
```

## 2. data 目录结构

运行数据统一放在 `data`，牛类和羊类相互隔离：

```text
data
  cow-detection
    models
      cow.pt
    dataset
      data.yaml
      train/images
      train/labels
      valid/images
      valid/labels
      test/images
      test/labels
    datasets
      自定义数据集
    outputs
      uploads             上传的原始图片
      annotated           画框后的图片
      videos/uploads      上传的原始视频
      videos/annotated    画框后的视频
      train_runs          训练输出
    app.db                管理员账号数据库，首次启动后生成

  sheep-detection
    models
      best.pt
      best-new.pt
    dataset
      data.yaml
      train/images
      train/labels
      valid/images
      valid/labels
      test/images
      test/labels
    datasets
      sheepV2
    outputs
      uploads
      annotated
      videos/uploads
      videos/annotated
      train_runs
```

`data.yaml` 由服务启动时自动写入，不再写本机绝对路径。Ultralytics 会以 `data.yaml` 所在目录作为数据集根目录：

```yaml
train: train/images
val: valid/images
test: test/images
nc: 1
names:
  0: cow
```

羊类对应 `data/sheep-detection/dataset`，类别名为 `sheep`。

## 3. 本地从零运行

推荐 Python 3.11。

```powershell
cd cow-detection-service
py -3.11 -m venv .venv
.\.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

确认模型文件存在：

```text
data/cow-detection/models/cow.pt
data/sheep-detection/models/best.pt
```

启动服务：

```powershell
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

检查服务：

```powershell
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/sheep/health
```

内置页面：

```text
http://127.0.0.1:8000/admin       统一后台
http://127.0.0.1:8000/web         牛类图片检测页面
http://127.0.0.1:8000/annotate    牛类标注修正页面
http://127.0.0.1:8000/sheep/web   羊类图片检测页面
```

默认管理员账号：

```text
username: admin
password: admin123
```

上线前必须修改默认密码和 JWT 密钥。

## 4. 配置说明

默认配置文件：`cow-detection-service/app/config.yaml`

```yaml
storage:
  data_root: ../data/cow-detection
model:
  active: cow.pt
dataset:
  class_name: cow
  class_id: 0
training:
  default_device: cpu
auth:
  jwt_secret: cow-detection-jwt-secret-change-me-2026
  jwt_expire_hours: 72
  initial_admin_username: admin
  initial_admin_password: admin123
```

常用环境变量：

```text
COW_DETECTION_DATA_ROOT=../data/cow-detection
COW_DETECTION_ACTIVE_MODEL=cow.pt
COW_DETECTION_CLASS_NAME=cow
COW_DETECTION_CLASS_ID=0
COW_DETECTION_DEFAULT_DEVICE=cpu

SHEEP_DETECTION_DATA_ROOT=../data/sheep-detection
SHEEP_DETECTION_ACTIVE_MODEL=best.pt
SHEEP_DETECTION_CLASS_NAME=sheep
SHEEP_DETECTION_CLASS_ID=0
SHEEP_DETECTION_DEFAULT_DEVICE=cpu

COW_DETECTION_JWT_SECRET=请改成强随机字符串
COW_DETECTION_INITIAL_ADMIN_USERNAME=admin
COW_DETECTION_INITIAL_ADMIN_PASSWORD=请改成强密码
```

## 5. 服务器部署

目录建议，保持代码和数据同级：

```text
deploy-root
  cow-detection-service      Python 服务代码
  data
    cow-detection            牛类运行数据
    sheep-detection          羊类运行数据
```

上传代码和数据后安装依赖：

```bash
cd deploy-root/cow-detection-service
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

手动启动：

```bash
cd deploy-root/cow-detection-service
source .venv/bin/activate
COW_DETECTION_DATA_ROOT=../data/cow-detection \
SHEEP_DETECTION_DATA_ROOT=../data/sheep-detection \
COW_DETECTION_ACTIVE_MODEL=cow.pt \
SHEEP_DETECTION_ACTIVE_MODEL=best.pt \
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

systemd 示例：`/etc/systemd/system/cow-detection.service`

```ini
[Unit]
Description=Cow and Sheep Detection FastAPI Service
After=network.target

[Service]
WorkingDirectory=<deploy-root>/cow-detection-service
Environment=COW_DETECTION_DATA_ROOT=../data/cow-detection
Environment=SHEEP_DETECTION_DATA_ROOT=../data/sheep-detection
Environment=COW_DETECTION_ACTIVE_MODEL=cow.pt
Environment=SHEEP_DETECTION_ACTIVE_MODEL=best.pt
Environment=COW_DETECTION_JWT_SECRET=change-this-secret
ExecStart=<deploy-root>/cow-detection-service/.venv/bin/python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
```

```bash
systemctl daemon-reload
systemctl enable cow-detection
systemctl start cow-detection
systemctl status cow-detection
journalctl -u cow-detection -f
```

服务器防火墙需要放行 `8000`，或者用 Nginx 反向代理到该端口。生产环境建议由 Java 后端转发调用 Python，前端不要直接暴露 Python 服务；如果浏览器直接跨域调用，需要额外配置 CORS。

## 6. 给 Java 调用的检测接口

基础地址示例：

```text
本地:   http://127.0.0.1:8000
服务器: http://服务器IP:8000
```

牛类接口没有前缀，羊类接口统一加 `/sheep` 前缀。

### 6.1 图片检测

```text
POST /detect/image
POST /sheep/detect/image
Content-Type: multipart/form-data
```

请求字段：

| 字段 | 类型 | 必填 | 默认值 | 说明 |
| --- | --- | --- | --- | --- |
| image | file | 是 | 无 | 图片文件，字段名必须是 `image` |
| conf | number | 否 | 0.25 | 置信度阈值 |
| iou | number | 否 | 0.45 | NMS IoU 阈值 |

curl 示例：

```bash
curl -X POST http://127.0.0.1:8000/detect/image \
  -F "image=@cow.jpg" \
  -F "conf=0.25" \
  -F "iou=0.45"

curl -X POST http://127.0.0.1:8000/sheep/detect/image \
  -F "image=@sheep.jpg" \
  -F "conf=0.25" \
  -F "iou=0.45"
```

返回示例：

```json
{
  "success": true,
  "image_id": "upload_20260609_180749_f5e8bae8",
  "cow_count": 2,
  "detections": [
    {
      "label": "cow",
      "confidence": 0.934602,
      "box": {
        "x1": 120,
        "y1": 80,
        "x2": 420,
        "y2": 360
      }
    }
  ],
  "original_image_url": "/outputs/uploads/upload_20260609_180749_f5e8bae8.jpg",
  "annotated_image_url": "/outputs/annotated/detect_20260609_180750_9df59652.jpg",
  "image_url": "/outputs/annotated/detect_20260609_180750_9df59652.jpg",
  "model_name": "cow.pt"
}
```

返回字段：

| 字段 | 说明 |
| --- | --- |
| success | 是否成功 |
| image_id | 上传图片 ID，保存人工修正标注时会用到 |
| cow_count | 检测到的目标数量。历史兼容字段，羊类接口也仍返回这个名字 |
| detections | 检测框数组 |
| detections[].label | 类别名，通常是 `cow` 或 `sheep` |
| detections[].confidence | 置信度 |
| detections[].box | 像素坐标，`x1/y1` 左上角，`x2/y2` 右下角 |
| original_image_url | 原始上传图片相对 URL |
| annotated_image_url | 画框结果图片相对 URL |
| image_url | 兼容字段，等同于 `annotated_image_url` |
| model_name | 本次使用的模型文件 |

羊类接口返回的图片 URL 会带 `/sheep` 前缀，例如：

```text
/sheep/outputs/annotated/detect_xxx.jpg
```

### 6.2 视频检测

```text
POST /detect/video
POST /sheep/detect/video
Content-Type: multipart/form-data
```

请求字段：

| 字段 | 类型 | 必填 | 默认值 | 说明 |
| --- | --- | --- | --- | --- |
| video | file | 是 | 无 | 视频文件，字段名必须是 `video` |
| conf | number | 否 | 0.25 | 置信度阈值 |
| iou | number | 否 | 0.45 | NMS IoU 阈值 |
| frame_stride | integer | 否 | 1 | 每隔多少帧检测一次，值越大越快但可能漏检 |
| max_seconds | number | 否 | 30 | 最多处理视频前多少秒 |

curl 示例：

```bash
curl -X POST http://127.0.0.1:8000/detect/video \
  -F "video=@cow.mp4" \
  -F "conf=0.25" \
  -F "iou=0.45" \
  -F "frame_stride=1" \
  -F "max_seconds=30"
```

返回示例：

```json
{
  "success": true,
  "video_id": "video_20260609_172125_c8c4dec5",
  "frame_count": 180,
  "processed_frame_count": 180,
  "fps": 25.0,
  "duration_seconds": 7.2,
  "unique_cow_count": 8,
  "max_cow_count_in_frame": 5,
  "tracking_reliable": true,
  "tracks": [
    {
      "track_id": 1,
      "label": "cow",
      "first_frame": 0,
      "last_frame": 142,
      "appear_frames": 130,
      "max_confidence": 0.934602,
      "first_time": 0.0,
      "last_time": 5.68,
      "duration_seconds": 5.72
    }
  ],
  "original_video_url": "/outputs/videos/uploads/video_20260609_172125_c8c4dec5.mp4",
  "result_video_url": "/outputs/videos/annotated/video_detect_20260609_172125_90083020.mp4",
  "video_url": "/outputs/videos/annotated/video_detect_20260609_172125_90083020.mp4",
  "model_name": "cow.pt"
}
```

返回字段：

| 字段 | 说明 |
| --- | --- |
| unique_cow_count | 按追踪 ID 去重后的目标数量。历史兼容字段，羊类接口也仍返回这个名字 |
| max_cow_count_in_frame | 单帧中最多同时出现的目标数量 |
| tracking_reliable | 是否拿到了稳定追踪 ID |
| tracks | 每个追踪目标的明细 |
| tracks[].track_id | 追踪 ID |
| tracks[].first_frame / last_frame | 首次/最后出现帧号 |
| tracks[].first_time / last_time | 首次/最后出现时间，单位秒 |
| original_video_url | 原始上传视频相对 URL |
| result_video_url / video_url | 画框后视频相对 URL |

视频数量不是逐帧相加，而是按 `track_id` 去重统计。

## 7. Java 对接要点

推荐调用链：

```text
浏览器前端 -> Java 后端 -> Python 检测服务 -> Java 后端 -> 浏览器前端
```

Java 上传给 Python 时，字段名必须和 Python 接口一致：

```text
图片: image
视频: video
conf: 0.25
iou: 0.45
```

Python 返回的是相对 URL，Java 返回给前端前需要拼接 Python 服务的可访问地址：

```text
Python 返回: /outputs/annotated/detect_xxx.jpg
前端访问:   http://服务器IP:8000/outputs/annotated/detect_xxx.jpg

羊类返回:   /sheep/outputs/annotated/detect_xxx.jpg
前端访问:   http://服务器IP:8000/sheep/outputs/annotated/detect_xxx.jpg
```

Spring Boot 图片转发示例：

```java
@PostMapping(value = "/api/detect/cow/image", consumes = MediaType.MULTIPART_FORM_DATA_VALUE)
public Map<String, Object> detectCowImage(@RequestParam("file") MultipartFile file) throws IOException {
    RestTemplate restTemplate = new RestTemplate();

    ByteArrayResource imageResource = new ByteArrayResource(file.getBytes()) {
        @Override
        public String getFilename() {
            return file.getOriginalFilename();
        }
    };

    MultiValueMap<String, Object> body = new LinkedMultiValueMap<>();
    body.add("image", imageResource);
    body.add("conf", "0.25");
    body.add("iou", "0.45");

    HttpHeaders headers = new HttpHeaders();
    headers.setContentType(MediaType.MULTIPART_FORM_DATA);

    HttpEntity<MultiValueMap<String, Object>> request = new HttpEntity<>(body, headers);
    ResponseEntity<Map> response = restTemplate.postForEntity(
        "http://127.0.0.1:8000/detect/image",
        request,
        Map.class
    );

    return response.getBody();
}
```

如果是羊类，把地址改为：

```text
http://127.0.0.1:8000/sheep/detect/image
```

视频接口同理，只需要把字段名从 `image` 改成 `video`，接口地址改成 `/detect/video` 或 `/sheep/detect/video`。

## 8. 其他常用接口

```text
GET  /health
GET  /sheep/health

GET  /models
POST /models/activate
POST /models/rename
POST /models/training-base

GET  /sheep/models
POST /sheep/models/activate
POST /sheep/models/rename
POST /sheep/models/training-base

GET  /dataset/status
GET  /sheep/dataset/status

POST /train/start
POST /train/stop
GET  /train/status

POST /sheep/train/start
POST /sheep/train/stop
GET  /sheep/train/status
```

训练启动请求：

```json
{
  "epochs": 20,
  "batch": 4,
  "imgsz": 640,
  "device": "cpu",
  "dataset_name": "default",
  "model_name": null
}
```

模型切换请求：

```json
{
  "model_name": "cow.pt"
}
```

## 9. 标注和数据集接口

这些接口主要给内置后台使用，Java 需要接入人工复核流程时也可以调用。

```text
POST /annotation/detect
POST /annotation/save
POST /dataset/upload-labeled

POST /sheep/annotation/detect
POST /sheep/annotation/save
POST /sheep/dataset/upload-labeled
```

`/dataset/upload-labeled` 请求为 `multipart/form-data`：

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| image | file | 是 | 原始图片 |
| detections | string | 是 | 检测框 JSON 字符串 |
| split | string | 否 | `train` 或 `val`，默认 `train` |
| dataset_name | string | 否 | 数据集名，默认 `default` |

`detections` 示例：

```json
[
  {
    "label": "cow",
    "box": {
      "x1": 120,
      "y1": 80,
      "x2": 420,
      "y2": 360
    }
  }
]
```

## 10. 文件访问接口

牛类：

```text
GET /outputs/uploads/{filename}
GET /outputs/annotated/{filename}
GET /outputs/videos/uploads/{filename}
GET /outputs/videos/annotated/{filename}
GET /dataset-files/{dataset_name}/{split}/images/{filename}
```

羊类：

```text
GET /sheep/outputs/uploads/{filename}
GET /sheep/outputs/annotated/{filename}
GET /sheep/outputs/videos/uploads/{filename}
GET /sheep/outputs/videos/annotated/{filename}
GET /sheep/dataset-files/{dataset_name}/{split}/images/{filename}
```

## 11. 常见问题

上传图片返回 `empty image`：文件为空，或 Java 转发时没有正确读取 `MultipartFile`。

返回 `model file not found`：检查 `models` 目录下是否有当前激活模型，例如 `cow.pt` 或 `best.pt`。

前端图片打不开：Python 返回的是相对 URL，Java 需要拼接 `http://服务器IP:8000`；如果用 Nginx 代理，则拼接代理后的域名。

羊类接口为什么也叫 `cow_count`：这是为了兼容早期前端/Java 字段名。实际类别看 `detections[].label` 和接口路径。

视频打不开：服务输出 mp4，但服务器需要允许访问 `/outputs/videos/annotated/...` 或 `/sheep/outputs/videos/annotated/...`。

生产环境文件会越来越多：定期清理 `outputs/uploads`、`outputs/annotated`、`outputs/videos` 和旧的 `outputs/train_runs`。
