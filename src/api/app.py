"""
Agent-Native Video Generation API
===================================
RESTful API for video generation (T2V / I2V)

Usage:
    python -m src.api.app
    
    # Then:
    curl -X POST http://localhost:8000/generate/i2v \
      -F "image=@input.jpg" \
      -F "prompt=A cat walking" \
      -F "num_frames=81" \
      -F "height=480" \
      -F "width=832"
"""
import os
import uuid
import time
import asyncio
from pathlib import Path
from typing import Optional
from dataclasses import dataclass, asdict

import torch
import imageio
from PIL import Image
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, BackgroundTasks
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field


# 应用配置
MODEL_DIR = Path(__file__).parent.parent.parent / "models" / "wan22-i2v"
OUTPUT_DIR = Path(__file__).parent.parent.parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)


# Pydantic Models
class I2VRequest(BaseModel):
    """图生视频请求"""
    image_path: str = Field(..., description="输入图片路径 (本地路径)")
    prompt: str = Field(..., description="文本提示词")
    negative_prompt: str = Field(default="", description="负向提示词")
    num_frames: int = Field(default=81, ge=1, le=129, description="帧数 (1-129, 步长 4)")
    height: int = Field(default=480, ge=1, le=1080, description="视频高度")
    width: int = Field(default=832, ge=1, le=1920, description="视频宽度")
    num_inference_steps: int = Field(default=50, ge=1, le=100, description="推理步数")
    guidance_scale: float = Field(default=6.0, ge=1.0, le=20.0, description="CFG 缩放因子")
    seed: Optional[int] = Field(default=None, description="随机种子")


class I2VResponse(BaseModel):
    """图生视频响应"""
    task_id: str
    status: str  # "processing", "completed", "failed"
    video_path: Optional[str] = None
    error: Optional[str] = None
    params: dict = {}


class T2VRequest(BaseModel):
    """文生视频请求"""
    prompt: str = Field(..., description="文本提示词")
    negative_prompt: str = Field(default="", description="负向提示词")
    num_frames: int = Field(default=81, ge=1, le=129, description="帧数 (1-129, 步长 4)")
    height: int = Field(default=480, ge=1, le=1080, description="视频高度")
    width: int = Field(default=832, ge=1, le=1920, description="视频宽度")
    num_inference_steps: int = Field(default=50, ge=1, le=100, description="推理步数")
    guidance_scale: float = Field(default=6.0, ge=1.0, le=20.0, description="CFG 缩放因子")
    seed: Optional[int] = Field(default=None, description="随机种子")


class T2VResponse(BaseModel):
    """文生视频响应"""
    task_id: str
    status: str
    video_path: Optional[str] = None
    error: Optional[str] = None
    params: dict = {}


# 任务状态存储
task_status: dict = {}


# 创建 FastAPI 应用
app = FastAPI(
    title="Agent Video Generation Platform",
    description="Agent-native video generation API powered by Wan2.2",
    version="0.1.0",
)


# 后台任务：生成视频
async def generate_i2v_task(
    task_id: str,
    image_path: str,
    prompt: str,
    negative_prompt: str,
    num_frames: int,
    height: int,
    width: int,
    num_inference_steps: int,
    guidance_scale: float,
    seed: Optional[int],
):
    """后台生成视频的任务"""
    try:
        task_status[task_id]["status"] = "processing"
        
        from src.models.wan_i2v_pipeline import WanI2VPipeline
        
        pipeline = WanI2VPipeline(model_dir=str(MODEL_DIR))
        pipeline.load()
        
        # 如果 image_path 是上传的文件，需要先保存
        if os.path.exists(image_path) and "upload_" in image_path:
            image = Image.open(image_path)
        else:
            image = image_path
            
        result = pipeline.generate(
            image_path=image_path,
            prompt=prompt,
            negative_prompt=negative_prompt,
            num_frames=num_frames,
            height=height,
            width=width,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            seed=seed,
            output_dir=str(OUTPUT_DIR),
        )
        
        if result.success:
            task_status[task_id]["status"] = "completed"
            task_status[task_id]["video_path"] = result.video_path
            task_status[task_id]["params"] = result.params
        else:
            task_status[task_id]["status"] = "failed"
            task_status[task_id]["error"] = result.error
            
    except Exception as e:
        task_status[task_id]["status"] = "failed"
        task_status[task_id]["error"] = str(e)


async def generate_t2v_task(
    task_id: str,
    prompt: str,
    negative_prompt: str,
    num_frames: int,
    height: int,
    width: int,
    num_inference_steps: int,
    guidance_scale: float,
    seed: Optional[int],
):
    """后台生成视频的任务"""
    try:
        task_status[task_id]["status"] = "processing"
        
        from src.models.wan_t2v_pipeline import WanT2VPipeline
        
        pipeline = WanT2VPipeline(model_dir=str(MODEL_DIR))
        pipeline.load()
        
        result = pipeline.generate(
            prompt=prompt,
            negative_prompt=negative_prompt,
            num_frames=num_frames,
            height=height,
            width=width,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            seed=seed,
            output_dir=str(OUTPUT_DIR),
        )
        
        if result.success:
            task_status[task_id]["status"] = "completed"
            task_status[task_id]["video_path"] = result.video_path
            task_status[task_id]["params"] = result.params
        else:
            task_status[task_id]["status"] = "failed"
            task_status[task_id]["error"] = result.error
            
    except Exception as e:
        task_status[task_id]["status"] = "failed"
        task_status[task_id]["error"] = str(e)


# API 路由
@app.post("/generate/i2v", response_model=I2VResponse)
async def generate_i2v(
    image: UploadFile = File(..., description="输入图片"),
    prompt: str = Form(..., description="文本提示词"),
    negative_prompt: str = Form(default="", description="负向提示词"),
    num_frames: int = Form(default=81),
    height: int = Form(default=480),
    width: int = Form(default=832),
    num_inference_steps: int = Form(default=50),
    guidance_scale: float = Form(default=6.0),
    seed: Optional[int] = Form(default=None),
):
    """
    图生视频 (Image-to-Video)
    
    - **image**: 输入图片
    - **prompt**: 文本提示词
    - **num_frames**: 帧数 (默认 81)
    - **height/width**: 视频尺寸
    """
    task_id = str(uuid.uuid4())
    
    # 保存上传的图片
    image_path = OUTPUT_DIR / f"upload_{task_id}.jpg"
    content = await image.read()
    with open(image_path, "wb") as f:
        f.write(content)
    
    # 记录任务状态
    task_status[task_id] = {
        "status": "queued",
        "video_path": None,
        "error": None,
        "params": {
            "prompt": prompt,
            "num_frames": num_frames,
            "height": height,
            "width": width,
            "num_inference_steps": num_inference_steps,
            "guidance_scale": guidance_scale,
            "seed": seed,
        }
    }
    
    # 启动后台任务
    asyncio.create_task(generate_i2v_task(
        task_id=task_id,
        image_path=str(image_path),
        prompt=prompt,
        negative_prompt=negative_prompt,
        num_frames=num_frames,
        height=height,
        width=width,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        seed=seed,
    ))
    
    return I2VResponse(
        task_id=task_id,
        status="queued",
    )


@app.post("/generate/t2v", response_model=T2VResponse)
async def generate_t2v(
    prompt: str = Form(..., description="文本提示词"),
    negative_prompt: str = Form(default="", description="负向提示词"),
    num_frames: int = Form(default=81),
    height: int = Form(default=480),
    width: int = Form(default=832),
    num_inference_steps: int = Form(default=50),
    guidance_scale: float = Form(default=6.0),
    seed: Optional[int] = Form(default=None),
):
    """
    文生视频 (Text-to-Video)
    
    - **prompt**: 文本提示词
    - **num_frames**: 帧数 (默认 81)
    - **height/width**: 视频尺寸
    """
    task_id = str(uuid.uuid4())
    
    # 记录任务状态
    task_status[task_id] = {
        "status": "queued",
        "video_path": None,
        "error": None,
        "params": {
            "prompt": prompt,
            "num_frames": num_frames,
            "height": height,
            "width": width,
            "num_inference_steps": num_inference_steps,
            "guidance_scale": guidance_scale,
            "seed": seed,
        }
    }
    
    # 启动后台任务
    asyncio.create_task(generate_t2v_task(
        task_id=task_id,
        prompt=prompt,
        negative_prompt=negative_prompt,
        num_frames=num_frames,
        height=height,
        width=width,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        seed=seed,
    ))
    
    return T2VResponse(
        task_id=task_id,
        status="queued",
    )


@app.get("/task/{task_id}", response_model=I2VResponse)
async def get_task_status(task_id: str):
    """查询任务状态"""
    if task_id not in task_status:
        raise HTTPException(status_code=404, detail="Task not found")
    
    status_data = task_status[task_id]
    
    if status_data["status"] == "completed":
        return I2VResponse(
            task_id=task_id,
            status="completed",
            video_path=status_data["video_path"],
            params=status_data["params"],
        )
    elif status_data["status"] == "failed":
        return I2VResponse(
            task_id=task_id,
            status="failed",
            error=status_data["error"],
        )
    else:
        return I2VResponse(
            task_id=task_id,
            status="processing",
            params=status_data["params"],
        )


@app.get("/video/{task_id}")
async def get_video(task_id: str):
    """获取生成的视频文件"""
    if task_id not in task_status:
        raise HTTPException(status_code=404, detail="Task not found")
    
    video_path = task_status[task_id].get("video_path")
    if not video_path or not os.path.exists(video_path):
        raise HTTPException(status_code=404, detail="Video not found")
    
    return FileResponse(video_path, media_type="video/mp4")


@app.get("/health")
async def health_check():
    """健康检查"""
    return {
        "status": "ok",
        "gpu": torch.cuda.is_available(),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A",
        "gpu_memory": torch.cuda.get_device_properties(0).total_mem / (1024**3) if torch.cuda.is_available() else 0,
        "models_loaded": any("loaded" in str(v) for v in task_status.values()),
    }


@app.get("/list/videos")
async def list_videos():
    """列出所有生成的视频"""
    videos = []
    for f in OUTPUT_DIR.glob("*.mp4"):
        stat = f.stat()
        videos.append({
            "filename": f.name,
            "path": str(f),
            "size": stat.st_size,
            "created": stat.st_ctime,
        })
    return {"videos": videos}


# 启动入口
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "src.api.app:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
    )
