# Agent-Native Video Generation Platform

## 1. 平台定位
*   **目标用户**: AI Agent (不面向人类，无 UI 界面)
*   **交互方式**: RESTful API (HTTP POST)
*   **核心能力**: 
    *   Text-to-Video (T2V): 文生视频
    *   Image-to-Video (I2V): 图生视频
*   **底层引擎**: Diffusers 原生 Python (彻底剔除 ComfyUI)
*   **部署环境**: H200 144GB / 2TB RAM / Ubuntu 22.04

## 2. 架构设计

```
┌─────────────┐     ┌──────────────┐     ┌───────────────┐
│   Agent     │────▶│  API Gateway │────▶│  Inference    │
│ (调用方)     │     │  (FastAPI)   │     │  Engine       │
│             │     │  - 鉴权      │     │  - Diffusers  │
│             │     │  - 队列      │     │  - Wan2.2 I2V │
│             │     │  - 异步      │     │  - Wan2.2 T2V │
└─────────────┘     └──────────────┘     └───────────────┘
```

## 3. 核心组件 (I2V)

| 组件 | 说明 | 大小 | 状态 |
| :--- | :--- | :--- | :--- |
| **Wan2.2-I2V Transformer** | 核心生成模型 (40层, 5120维) | ~28GB | ⬜ 待下载 |
| **CLIP Vision (xlm-roberta)** | 图片编码器 (理解输入图) | ~1GB | ⬜ 待下载 |
| **VAE** | 潜空间解码器 | ~240MB | ⬜ 待下载 |
| **UMT5-XXL** | 文本编码器 | ~10GB | ⬜ 待下载 |
| **Diffusers Pipeline** | 推理调度逻辑 | - | ⬜ 待安装 |

> **注意**: Wan2.2 I2V 与 T2V 的架构不同，I2V 需要额外加载 CLIP 编码器。

## 4. 技术栈

| 层级 | 技术选型 |
| :--- | :--- |
| **运行时** | Python 3.10 (Conda: `visual`) |
| **深度学习** | PyTorch 2.4 + CUDA 12.1 |
| **推理框架** | HuggingFace Diffusers + Transformers |
| **API 服务** | FastAPI + Uvicorn |
| **异步任务** | Celery + Redis (暂用同步 API，后续扩展) |
| **模型管理** | 本地 `models/` 目录 + Git LFS (可选) |

## 3. 研发进度表 (Roadmap)

### Phase 1: 基础推理 ✅
- [x] **模型下载**: 下载 Wan2.2 I2V 完整权重 (Transformer + CLIP + VAE + T5)
- [x] **核心代码**: 编写 `src/models/wan_i2v_pipeline.py` (纯 Diffusers 推理)
- [x] **核心代码**: 编写 `src/models/wan_t2v_pipeline.py` (文生视频支持)
- [ ] **单元测试**: 编写 `tests/test_i2v_pipeline.py` (小尺寸验证)
- [ ] **内存优化**: H200 144GB 足够，需确保 FP16 + 显存优化

### Phase 2: API 服务 ✅
- [x] **API 设计**: 定义 `POST /generate/i2v` 和 `POST /generate/t2v`
- [x] **服务实现**: `src/api/app.py` (FastAPI 路由)
- [x] **状态管理**: 添加任务 ID、进度回调机制
- [ ] **文件管理**: 输入图/输出视频的存储与 URL 返回

### Phase 3: Agent 集成
- [ ] **Tool 封装**: 注册为 Hermes Agent 的 Function Calling 工具
- [ ] **错误处理**: 生成失败、超时、显存不足的 graceful 处理
- [ ] **监控**: 添加 API 日志和 GPU 利用率监控

## 6. 环境依赖 (Conda: visual)

```bash
# 已安装
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install diffusers transformers accelerate
pip install fastapi uvicorn pydantic python-multipart

# 待安装 (下载模型时可能需要)
# pip install huggingface_hub  # 模型下载工具
```

## 7. 已知限制

1. **网络**: 服务器无外网访问，模型下载需提前准备或使用内网源
2. **显存**: 虽然 H200 144GB 足够，但 14B 模型 I2V 推理需 FP16 + 优化 (sageattn/paged)
3. **延迟**: 单次生成约 30-60 秒 (81帧, 480p)，需异步队列支持高并发

---

> **更新日志**:
> - 2026-04-22: 项目初始化，剔除 ComfyUI，改用 Diffusers 原生方案
