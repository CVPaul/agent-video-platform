"""
Wan2.2 I2V Model Downloader
============================
下载图生视频所需的完整模型权重

使用:
    python download_models.py
"""
import os
import sys
from huggingface_hub import snapshot_download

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
    print(f"\n{'='*60}")
    print(f"Downloading: {repo_id}")
    print(f"Destination: {local_dir}")
    print(f"{'='*60}\n")
    
    try:
        local_path = snapshot_download(
            repo_id=repo_id,
            local_dir=local_dir,
            local_dir_use_symlinks=False,
            resume_download=True,
        )
        print(f"✓ Downloaded to: {local_path}")
        return True
    except Exception as e:
        print(f"✗ Error: {e}")
        return False

def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    
    print("\n🚀 Wan2.2 I2V Model Downloader")
    print("=" * 60)
    
    total = len(MODELS)
    success = 0
    
    for repo_id, local_dir in MODELS.items():
        if download_model(repo_id, local_dir):
            success += 1
    
    print(f"\n{'='*60}")
    print(f"Download complete: {success}/{total} models")
    print("=" * 60)
    
    if success == total:
        print("\n✅ All models downloaded successfully!")
    else:
        print(f"\n⚠️  {total - success} models failed to download.")
        print("Please check network and try again.")
        sys.exit(1)

if __name__ == "__main__":
    main()
