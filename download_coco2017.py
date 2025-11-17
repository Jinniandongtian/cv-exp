#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
下载 COCO 2017 数据集
参考: https://cocodataset.org/#download
"""
import os
import subprocess
from pathlib import Path

# COCO 2017 数据集下载链接
COCO_URLS = {
    'train_images': 'http://images.cocodataset.org/zips/train2017.zip',
    'val_images': 'http://images.cocodataset.org/zips/val2017.zip',
    'annotations': 'http://images.cocodataset.org/annotations/annotations_trainval2017.zip'
}

BASE_DIR = Path("/root/autodl-tmp/SegNeXt")
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

def download_file(url, dest_dir):
    """使用 wget 下载文件"""
    filename = url.split('/')[-1]
    dest_path = dest_dir / filename
    
    # 检查文件是否已存在
    if dest_path.exists():
        print(f"文件已存在: {dest_path}")
        return dest_path
    
    print(f"正在下载: {url}")
    print(f"保存到: {dest_path}")
    
    try:
        # 使用 wget 下载，支持断点续传
        cmd = ['wget', '-c', '--progress=bar:force', url, '-O', str(dest_path)]
        subprocess.run(cmd, check=True)
        print(f"下载完成: {dest_path}")
        return dest_path
    except subprocess.CalledProcessError as e:
        print(f"下载失败: {e}")
        return None
    except FileNotFoundError:
        print("错误: 未找到 wget 命令，尝试使用 Python requests...")
        # 如果没有 wget，尝试使用 requests
        try:
            import requests
            response = requests.get(url, stream=True)
            response.raise_for_status()
            
            total_size = int(response.headers.get('content-length', 0))
            downloaded = 0
            
            with open(dest_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
                        downloaded += len(chunk)
                        if total_size > 0:
                            percent = (downloaded / total_size) * 100
                            print(f"\r进度: {percent:.1f}%", end='', flush=True)
            print(f"\n下载完成: {dest_path}")
            return dest_path
        except ImportError:
            print("错误: 需要安装 requests 库: pip install requests")
            return None

def extract_zip(zip_path, dest_dir):
    """解压 zip 文件"""
    if not zip_path or not zip_path.exists():
        print(f"文件不存在，无法解压: {zip_path}")
        return False
    
    print(f"正在解压: {zip_path}")
    try:
        import zipfile
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(dest_dir)
        print(f"解压完成: {zip_path}")
        return True
    except Exception as e:
        print(f"解压失败: {e}")
        return False

def main():
    print("=" * 60)
    print("COCO 2017 数据集下载脚本")
    print("参考: https://cocodataset.org/#download")
    print("=" * 60)
    
    # 下载文件
    downloaded_files = {}
    for name, url in COCO_URLS.items():
        print(f"\n[{name}]")
        file_path = download_file(url, DATA_DIR)
        downloaded_files[name] = file_path
    
    # 解压文件
    print("\n" + "=" * 60)
    print("开始解压文件...")
    print("=" * 60)
    
    for name, file_path in downloaded_files.items():
        if file_path:
            extract_zip(file_path, DATA_DIR)
    
    print("\n" + "=" * 60)
    print("数据集下载完成！")
    print(f"数据目录: {DATA_DIR}")
    print("=" * 60)
    print("\n预期目录结构:")
    print("data/")
    print("  ├── annotations/")
    print("  │   ├── instances_train2017.json")
    print("  │   ├── instances_val2017.json")
    print("  │   └── ...")
    print("  ├── train2017/")
    print("  │   ├── *.jpg")
    print("  │   └── ...")
    print("  └── val2017/")
    print("      ├── *.jpg")
    print("      └── ...")

if __name__ == '__main__':
    main()






