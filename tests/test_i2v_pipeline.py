"""
Tests for I2V Pipeline
"""
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.wan_i2v_pipeline import VideoGenerationResult


class TestVideoGenerationResult(unittest.TestCase):
    """测试 VideoGenerationResult 数据类"""
    
    def test_default_values(self):
        """测试默认值"""
        result = VideoGenerationResult()
        self.assertEqual(result.video_path, "")
        self.assertEqual(result.duration, 0.0)
        self.assertEqual(result.fps, 16)
        self.assertEqual(result.width, 0)
        self.assertEqual(result.height, 0)
        self.assertIsNone(result.frames)
        self.assertFalse(result.success)
        self.assertIsNone(result.error)
        self.assertEqual(result.params, {})
        
    def test_custom_values(self):
        """测试自定义值"""
        result = VideoGenerationResult(
            video_path="/path/to/video.mp4",
            duration=5.0,
            fps=16,
            width=832,
            height=480,
            success=True,
        )
        self.assertEqual(result.video_path, "/path/to/video.mp4")
        self.assertEqual(result.duration, 5.0)
        self.assertTrue(result.success)
        
    def test_save_with_frames(self):
        """测试保存视频"""
        import numpy as np
        
        # 创建 2 帧 32x32 的测试视频
        frames = np.random.randint(0, 255, (2, 32, 32, 3), dtype=np.uint8)
        
        result = VideoGenerationResult(
            frames=frames,
            fps=2,
        )
        
        test_path = "/tmp/test_save.mp4"
        saved_path = result.save(test_path)
        
        self.assertTrue(os.path.exists(saved_path))
        self.assertEqual(saved_path, test_path)
        self.assertEqual(result.video_path, test_path)
        self.assertEqual(result.duration, 1.0)  # 2 frames / 2 fps
        
        # 清理
        if os.path.exists(saved_path):
            os.remove(saved_path)
            
    def test_save_without_frames_raises_error(self):
        """测试没有帧时保存应该失败"""
        result = VideoGenerationResult()
        with self.assertRaises(ValueError):
            result.save("/tmp/test.mp4")


class TestWanI2VPipeline(unittest.TestCase):
    """测试 WanI2VPipeline (需要实际模型，标记为 skipped)"""
    
    @unittest.skip("Requires model weights")
    def test_load_pipeline(self):
        """测试模型加载"""
        from src.models.wan_i2v_pipeline import WanI2VPipeline
        
        pipeline = WanI2VPipeline(model_dir="models/wan22-i2v/")
        # pipeline.load()  # 需要模型权重
        
    @unittest.skip("Requires model weights")
    def test_generate(self):
        """测试视频生成"""
        from src.models.wan_i2v_pipeline import WanI2VPipeline
        from PIL import Image
        
        pipeline = WanI2VPipeline(model_dir="models/wan22-i2v/")
        
        # 创建测试图片
        test_image = Image.new("RGB", (832, 480), color="red")
        
        # 保存测试图片
        test_image_path = "/tmp/test_input.jpg"
        test_image.save(test_image_path)
        
        # 生成视频
        result = pipeline.generate(
            image_path=test_image_path,
            prompt="A red square",
            num_frames=5,  # 小帧数用于测试
            output_dir="/tmp/",
        )
        
        self.assertTrue(result.success)
        self.assertIsNotNone(result.frames)
        self.assertEqual(result.frames.shape[0], 5)  # 5 帧
        
        # 清理
        if os.path.exists(test_image_path):
            os.remove(test_image_path)


class TestAPIEndpoints(unittest.TestCase):
    """测试 API 端点"""
    
    def test_health_check(self):
        """测试健康检查端点"""
        from src.api.app import app
        from fastapi.testclient import TestClient
        
        client = TestClient(app)
        response = client.get("/health")
        
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "ok")
        
    def test_list_videos_empty(self):
        """测试列出视频 (空目录)"""
        from src.api.app import app
        from fastapi.testclient import TestClient
        
        client = TestClient(app)
        response = client.get("/list/videos")
        
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["videos"], [])


if __name__ == "__main__":
    unittest.main()
