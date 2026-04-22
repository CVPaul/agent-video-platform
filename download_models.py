"""
Wan2.2 I2V Model Downloader
============================
下载图生视频所需的完整模型权重

使用:
    python download_models.py
"""
import os
import sys
import logging
from huggingface_hub import snapshot_download

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(message)s')

# 模型列表 (ID -> 本地目录)
MODELS = {
    # Transformer (核心生成模型)
    "Wan-AI/Wan2.1-I2V-14B-480P": "models/wan22-i2v/transformer",
    
    # CLIP Vision (图片编码器)
    "openai/clip-vit-huge-patch14": "models/wan22-i2v/clip",
    
    # T5 Text Encoder
    "google/umt5-xxl": "models/wan22-i2v/text_encoder",
    
    # VAE (视频解码器)
    "Wan-AI/Wan2.1-VAE": "models/wan22-i2v/vae",
}

def download_model(repo_id: str, local_dir: str):
    """下载单个模型"""
    logging.info(f"\n{'='*60}")
    logging.info(f"Downloading: {repo_id}")
    logging.info(f"Destination: {local_dir}")
    logging.info(f"{'='*60}\n")
    
    try:
        local_path = snapshot_download(
            repo_id=repo_id,
            local_dir=local_dir,
            local_dir_use_symlinks=False,
            resume_download=True,
        )
        logging.info(f"✓ Downloaded to: {local_path}")
        return True
    except Exception as e:
        logging.info(f"✗ Error: {e}")
        return False

def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    
    logging.info("\n🚀 Wan2.2 I2V Model Downloader")
    logging.info("=" * 60)
    
    total = len(MODELS)
    success = 0
    
    for repo_id, local_dir in MODELS.items():
        if download_model(repo_id, local_dir):
            success += 1
    
    logging.info(f"\n{'='*60}")
    logging.info(f"Download complete: {success}/{total} models")
    logging.info("=" * 60)
    
    if success == total:
        logging.info("\n✅ All models downloaded successfully!")
    else:
        logging.info(f"\n⚠️  {total - success} models failed to download.")
        logging.info("Please check network and try again.")
        sys.exit(1)

if __name__ == "__main__":
    main()
