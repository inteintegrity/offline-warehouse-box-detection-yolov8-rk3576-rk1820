# Offline Warehouse Box Detection with YOLOv8 on RK3576 + RK1820 AI Edge Platform

这个仓库用于演示：在 **RK3576 + RK1820** 边缘 AI 平台上，离线部署 YOLOv8（箱体/货箱检测）的完整流程与一个可直接运行的 Web Demo（图片上传 → RK1820 推理 → 返回可视化结果）。

> 说明：仓库内包含示例 `RKNN` 模型与权重文件（见 `model/`），方便离线部署复现。

## 目录结构

- `model/`
  - `best.rknn`：RKNN 模型文件
  - `best.weight`：权重文件（由 RKNN3Lite 加载）
- `server/`：FastAPI 服务端（RK1820 推理 + Web UI）
  - `main.py`：主入口（首页 + `/detect` 接口 + 静态文件挂载）
  - `detector.py`：RKNN3Lite 推理封装（`target="rk1820"`）
  - `static/result/`：服务端推理结果输出目录（默认不提交生成图片）
- `examples/`：示例输入图片
- `result/`：示例输出图片（保留 `test_result.jpg` 作为展示）

## 环境与依赖

### Python 依赖（用于 Web Demo）

参考 `requirements.txt`：

```bash
pip install -r requirements.txt
```

### RKNN3Lite / RK1820 运行环境

`server/detector.py` 会尝试把 `server/../rknn3_env` 下的 `site-packages` 加到 `sys.path`，用于加载：

- `rknn3lite.api.rknn3_lite.RKNN3Lite`

因此你可以按自己的系统情况准备一个目录结构类似的 Python 环境（例如把 Rockchip 提供的相关包放到 `rknn3_env` 中）。

## 模型准备与转换（概述）

下面给出一个常见的离线部署路线（示意），具体命令会随你的训练代码、RKNN Toolkit 版本略有差异：

1. 训练/微调 YOLOv8（得到 `best.pt`）
2. 导出 ONNX：`yolo export model=best.pt format=onnx imgsz=640`
3. 使用 RKNN Toolkit / RKNN3 工具链将 ONNX 转换为 RKNN（并生成运行需要的权重/辅助文件）
4. 将产物放入 `model/`，并在 `server/detector.py` 中确认路径：
   - `MODEL = "../model/best.rknn"`
   - `WEIGHT = "../model/best.weight"`

## 运行 Demo（FastAPI）

在设备侧安装好依赖与 RKNN3Lite 运行环境后，在仓库根目录执行：

```bash
python -m uvicorn server.main:app --host 0.0.0.0 --port 8000
```

然后浏览器访问：

- `http://<device-ip>:8000/`

页面选择图片后点击“开始检测”，服务端会调用 RK1820 进行推理，并返回检测数量以及可视化结果图片。

## 结果示例

输入示例：`examples/test.jpg`  
输出示例：`result/test_result.jpg`

### 推理结果预览

以下图片为仓库内置的离线推理可视化结果：

![RK3576 + RK1820 offline inference result](result/test_result.jpg)

## License

MIT License（见 `LICENSE`）。
