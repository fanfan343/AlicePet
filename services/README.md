# services/ · 进程外按需 AI 子服务目录

为了保持 `AlicePet` 主程序极致轻量、省电且稳定，所有重型 AI 推理或外部桥接服务都放在本目录中，作为**按需启停的独立子服务**运行（关闭即 0 VRAM，通过本地 HTTP / stdio MCP / VMC-OSC 与主程序通信）：

- `services/bridge/`：零依赖 Python 标准库 MCP 桥（`alicepet_mcp.py`）与 ZeroClaw 配置模板，对接主程序 `127.0.0.1:39550`。
- `services/motion/`：本地无界面 MediaPipe 精捕服务（52 通道 ARKit 表情 + 上半身 + 十指，走本机 VMC/OSC 推送）。
- `services/ardy/`：ARDY Mini 文本生成全身动作服务（MiniLM 蒸馏文本编码器 + ARDY-Core40 纯 ONNX，20fps 自回归流式推 VMC，走独立混合通道）。
- `services/scene/`：画中世界（Mode 2）离线高画质深度推理脚本（Apple `Depth Pro 2` PyTorch M1 `fp16` 约 1.9–2.5s；日常建房已直接内置于主程序 Swift Core ML，无需启动 Python）。
- `services/tts/`：音频驱动 52 通道 ARKit 表情与叠加头部微动服务，支持 **NVIDIA Audio2Face-3D v2.3.1 Claire**（ONNX + 52-D 缓存求解器，支持 10 种原生显式情绪与真实上脸眉眼动态）与 **`LAM_Audio2Expression`**（INT8 ONNX 极速纯口型兜底），走独立 `audioFaceChannel` 通道。
- `services/llm/`：预留用于未来本地 STT / TTS / System-1 轻量直觉模型等按需独立进程。

> 注意：模型权重、Python 虚拟环境（`.venv`）、Node 依赖与运行缓存均已被根目录 `.gitignore` 排除，切勿提交到 Git。
