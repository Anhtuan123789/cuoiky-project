#!/usr/bin/env python3
"""
Script tải YOLO files (cfg, names, weights)
"""

import urllib.request
import os
from pathlib import Path

def download_file(url, filename, file_size):
    """Tải file từ URL"""
    if os.path.exists(filename):
        print(f"✓ {filename} đã tồn tại")
        return
    
    print(f"Đang tải {filename} ({file_size})...")
    try:
        urllib.request.urlretrieve(url, filename)
        print(f"✓ Đã tải {filename} thành công")
    except Exception as e:
        print(f"✗ Lỗi khi tải {filename}: {e}")

def main():
    """Tải tất cả file cần thiết"""
    print("=== YOLO Files Downloader ===\n")
    
    # Các file cần tải
    files = [
        ("https://raw.githubusercontent.com/pjreddie/darknet/master/cfg/yolov3.cfg", 
         "yolov3.cfg", "120 KB"),
        
        ("https://raw.githubusercontent.com/pjreddie/darknet/master/data/coco.names", 
         "coco.names", "1 KB"),
        
        ("https://pjreddie.com/media/files/yolov3.weights", 
         "yolov3.weights", "236 MB"),
    ]
    
    # Chuyển sang thư mục dự án
    project_dir = Path(__file__).parent
    os.chdir(project_dir)
    
    # Tải từng file
    for url, filename, size in files:
        download_file(url, filename, size)
    
    print("\n✓ Hoàn thành! Bạn có thể chạy main.py")

if __name__ == "__main__":
    main()
