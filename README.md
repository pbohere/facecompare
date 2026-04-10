# FastAPI Face Compare

基于 FastAPI 的 1:1 人脸比对服务，推理链路为 MTCNN ONNX 检测 + 五点对齐 + ArcFace ONNX embedding + cosine similarity。

这个项目适合做轻量的人脸核验 API 原型，也适合当作一个清晰、容易继续扩展的 ONNX 推理服务模板。

## Features

- `GET /health` 提供基础健康检查
- `POST /api/v1/face/verify` 支持 1:1 人脸比对
- 支持 `multipart/form-data` 文件上传
- 支持 `application/json` 的 base64 / data URL 输入
- 可选返回对齐后的人脸图片 base64
- 检测到多人脸时默认选最大人脸
- 统一 JSON 错误结构，方便前端或网关集成
- 默认关闭远程图片 URL 输入，避免公开部署时出现 SSRF 风险

## Architecture

```text
Client
  -> FastAPI route
  -> ImageLoader
  -> MTCNN detector
  -> FaceAligner
  -> ArcFace embedder
  -> cosine similarity
  -> JSON response
```

代码按职责拆分在这些目录中：

```text
app/
  api/routes/      # 路由层
  core/            # 配置、日志、异常
  schemas/         # 请求/响应模型
  services/        # 图像加载、检测、对齐、embedding、比对
  static/          # 简易测试页面
  main.py
tests/
models/
run.py
requirements.txt
```

## Quick Start

建议使用 Python 3.11。

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
python run.py
```

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
python run.py
```

启动后默认访问：

- Swagger: `http://127.0.0.1:8000/docs`
- ReDoc: `http://127.0.0.1:8000/redoc`
- Health: `http://127.0.0.1:8000/health`

如果开启 `ENABLE_TEST_PAGE=true`，还可以访问：

- Test Page: `http://127.0.0.1:8000/static/index.html`

## Docker

构建镜像：

```bash
docker build -t facecompare:latest .
```

运行容器：

```bash
docker run --rm -p 8000:8000 --env-file .env -v ./models:/app/models facecompare:latest
```

或者直接使用 Docker Compose：

```bash
docker compose up --build
```

说明：

- 容器内服务监听 `0.0.0.0:8000`
- `./models` 会挂载到容器内 `/app/models`
- 如果宿主机目录里没有模型，服务首次启动时会自动下载
- `docker-compose.yml` 默认读取仓库根目录下的 `.env`

## Configuration

常用配置项：

- `APP_HOST` / `APP_PORT`
- `APP_RELOAD`
- `APP_WORKERS`
- `APP_LOG_LEVEL`
- `APP_ACCESS_LOG`
- `FACE_VERIFY_THRESHOLD`
- `MTCNN_MIN_FACE_SIZE`
- `MTCNN_SCALE_FACTOR`
- `MTCNN_THRESHOLD_STAGE1`
- `MTCNN_THRESHOLD_STAGE2`
- `MTCNN_THRESHOLD_STAGE3`
- `ARCFACE_MODEL_DIR`
- `ARCFACE_MODEL_NAME`
- `ARCFACE_MODEL_URL`
- `ONNX_PROVIDER`
- `ALLOW_IMAGE_URL_INPUTS`
- `ENABLE_TEST_PAGE`

说明：

- 默认使用 `CPUExecutionProvider`
- 如果本地不存在 `models/arcface.onnx`，服务会在首次初始化时自动下载模型
- 建议不要把大型 ONNX 模型直接提交到 GitHub 仓库，仓库中只保留下载逻辑和说明

## API

### `GET /health`

示例响应：

```json
{
  "status": "ok",
  "threshold": 0.5,
  "algorithm": {
    "detector": "MTCNN-ONNX",
    "embedder": "ArcFace",
    "runtime": "ONNXRuntime"
  }
}
```

### `POST /api/v1/face/verify`

方式 1，文件上传：

```bash
curl -X POST "http://127.0.0.1:8000/api/v1/face/verify" \
  -F "file1=@./face1.jpg" \
  -F "file2=@./face2.jpg" \
  -F "return_face_image=true"
```

方式 2，JSON + base64：

```bash
curl -X POST "http://127.0.0.1:8000/api/v1/face/verify" \
  -H "Content-Type: application/json" \
  -d '{
    "image1": "BASE64_IMAGE_1",
    "image2": "BASE64_IMAGE_2",
    "return_face_image": true
  }'
```

方式 3，JSON + image URL：

```bash
curl -X POST "http://127.0.0.1:8000/api/v1/face/verify" \
  -H "Content-Type: application/json" \
  -d '{
    "image1": "https://example.com/face1.jpg",
    "image2": "https://example.com/face2.jpg"
  }'
```

注意：远程 URL 输入默认关闭，只有在显式设置 `ALLOW_IMAGE_URL_INPUTS=true` 时才可用。

成功响应示例：

```json
{
  "success": true,
  "similarity": 0.732845,
  "same_person": true,
  "threshold": 0.5,
  "algorithm": {
    "detector": "MTCNN-ONNX",
    "embedder": "ArcFace",
    "runtime": "ONNXRuntime",
    "model_path": "models/arcface.onnx",
    "provider": "CPUExecutionProvider"
  },
  "image1": {
    "detect_score": 0.998423,
    "bbox": [120, 88, 310, 285],
    "aligned_face_base64": "iVBORw0KGgoAAA..."
  },
  "image2": {
    "detect_score": 0.997851,
    "bbox": [95, 64, 286, 257],
    "aligned_face_base64": "iVBORw0KGgoAAA..."
  },
  "error": null
}
```

失败响应示例：

```json
{
  "success": false,
  "error": {
    "code": "face_not_found",
    "message": "No face detected in image"
  }
}
```

## Local Development

运行测试：

```bash
pytest
```

这个仓库已经包含一套最小 CI，推到 GitHub 后会自动跑接口 smoke tests。

## Open Source Checklist

如果你要把它整理成更像样的公开仓库，建议保持这几个习惯：

- 不要提交 `.env`
- 不要提交本地缓存和 `__pycache__`
- 不要直接提交大模型文件到 GitHub
- 在 README 里明确模型来源、阈值说明和安全边界
- 对公网部署默认关闭 image URL 输入

## Next Ideas

- 增加模型预热和启动期 readiness 检查
- 增加批量比对接口
- 增加更细粒度的错误码和审计日志
- 为 detector/embedder 做可插拔抽象
- 补充 benchmark 与示例图片
