#!/usr/bin/env python3
"""
Script để tải Face Mask Dataset từ Kaggle.

Luồng chạy:
1. Kiểm tra và cài đặt package kaggle nếu cần.
2. Kiểm tra file cấu hình Kaggle API key tại ~/.kaggle/kaggle.json.
3. Tải dataset từ Kaggle và giải nén vào data/mask_dataset.
4. Kiểm tra số ảnh trong thư mục mask/ và no_mask/.

Cần cài đặt kaggle package và cấu hình API key trước.
"""

import os
import subprocess
import sys
from pathlib import Path

def install_kaggle():
    """Cài đặt kaggle package nếu chưa có"""
    try:
        import kaggle
        print("✓ Kaggle package đã được cài đặt")
        return True
    except ImportError:
        print("Đang cài đặt kaggle package...")
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "kaggle"])
            print("✓ Đã cài đặt kaggle package thành công")
            return True
        except subprocess.CalledProcessError:
            print("✗ Lỗi khi cài đặt kaggle package")
            return False

def check_kaggle_auth():
    """Kiểm tra xem đã cấu hình Kaggle API key chưa"""
    kaggle_dir = Path.home() / ".kaggle"
    api_key_file = kaggle_dir / "kaggle.json"

    if not api_key_file.exists():
        print("⚠ Chưa tìm thấy Kaggle API key")
        print("\nHướng dẫn cấu hình Kaggle API:")
        print("1. Truy cập: https://www.kaggle.com/account")
        print("2. Tạo API token (Create New API Token)")
        print("3. Tải file kaggle.json về")
        print("4. Đặt file vào thư mục:", kaggle_dir)
        print("5. Chạy lại script này")
        return False

    # Kiểm tra quyền truy cập file
    try:
        api_key_file.chmod(0o600)  # Chỉ owner có thể đọc/ghi
        print("✓ Kaggle API key đã được cấu hình")
        return True
    except Exception as e:
        print(f"✗ Lỗi khi cấu hình quyền file: {e}")
        return False

def download_dataset():
    """Tải dataset từ Kaggle"""
    dataset_path = "data/mask_dataset"

    # Tạo thư mục nếu chưa có
    os.makedirs(dataset_path, exist_ok=True)
    os.makedirs(os.path.join(dataset_path, "mask"), exist_ok=True)
    os.makedirs(os.path.join(dataset_path, "no_mask"), exist_ok=True)

    print("Đang tải Face Mask Dataset từ Kaggle...")
    try:
        # Tải dataset
        subprocess.check_call([
            sys.executable, "-m", "kaggle", "datasets", "download",
            "-d", "dataclusterlabs/face-mask-dataset",
            "-p", dataset_path,
            "--unzip"
        ])
        print("✓ Đã tải dataset thành công")

        # Kiểm tra nội dung
        mask_dir = os.path.join(dataset_path, "mask")
        no_mask_dir = os.path.join(dataset_path, "no_mask")

        mask_files = len([f for f in os.listdir(mask_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
        no_mask_files = len([f for f in os.listdir(no_mask_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])

        print(f"✓ Tìm thấy {mask_files} hình ảnh đeo khẩu trang")
        print(f"✓ Tìm thấy {no_mask_files} hình ảnh không đeo khẩu trang")

        if mask_files == 0 or no_mask_files == 0:
            print("⚠ Dataset có thể chưa được tổ chức đúng cách")
            print("Vui lòng kiểm tra và sắp xếp hình ảnh vào thư mục mask/ và no_mask/")

        return True

    except subprocess.CalledProcessError as e:
        print(f"✗ Lỗi khi tải dataset: {e}")
        print("\nHướng dẫn thủ công:")
        print("1. Truy cập: https://www.kaggle.com/datasets/dataclusterlabs/face-mask-dataset")
        print("2. Tải dataset về máy")
        print("3. Giải nén vào thư mục data/mask_dataset/")
        print("4. Sắp xếp hình ảnh vào mask/ và no_mask/")
        return False

def main():
    print("=== Face Mask Dataset Downloader ===\n")

    # Cài đặt kaggle
    if not install_kaggle():
        return

    # Kiểm tra authentication
    if not check_kaggle_auth():
        return

    # Tải dataset
    if download_dataset():
        print("\n🎉 Hoàn thành! Dataset đã sẵn sàng để train.")
        print("Chạy 'python train.py' để bắt đầu training.")
    else:
        print("\n❌ Có lỗi xảy ra. Vui lòng thử lại hoặc tải thủ công.")

if __name__ == "__main__":
    main()