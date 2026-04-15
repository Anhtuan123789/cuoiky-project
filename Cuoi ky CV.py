import cv2  # Thư viện OpenCV để xử lý hình ảnh
import numpy as np  # Thư viện NumPy để xử lý mảng
import os  # Thư viện os để làm việc với hệ thống file
from sklearn.model_selection import train_test_split  # Hàm chia dataset thành train và test

class DatasetLoader:  # Lớp để load dataset hình ảnh
    def __init__(self, data_dir):  # Khởi tạo với đường dẫn thư mục dataset
        self.data_dir = data_dir  # Lưu đường dẫn dataset

    def load_images_from_folder(self, folder, label):  # Hàm load hình ảnh từ thư mục với nhãn
        images = []  # Danh sách hình ảnh
        labels = []  # Danh sách nhãn
        for filename in os.listdir(folder):  # Duyệt qua từng file trong thư mục
            img_path = os.path.join(folder, filename)  # Đường dẫn đầy đủ của file
            if os.path.isfile(img_path):  # Kiểm tra nếu là file
                img = cv2.imread(img_path)  # Đọc hình ảnh
                if img is not None:  # Nếu đọc thành công
                    img = cv2.resize(img, (128, 128))  # Resize về 128x128
                    img = img / 255.0  # Chuẩn hóa về [0,1]
                    images.append(img)  # Thêm vào danh sách
                    labels.append(label)  # Thêm nhãn
        return images, labels  # Trả về danh sách hình ảnh và nhãn

    def load_dataset(self):  # Hàm load toàn bộ dataset
        mask_dir = os.path.join(self.data_dir, 'mask')  # Thư mục hình có khẩu trang
        no_mask_dir = os.path.join(self.data_dir, 'no_mask')  # Thư mục hình không khẩu trang

        mask_images, mask_labels = self.load_images_from_folder(mask_dir, [1, 0])  # Load hình có khẩu trang, nhãn [1,0]
        no_mask_images, no_mask_labels = self.load_images_from_folder(no_mask_dir, [0, 1])  # Load hình không khẩu trang, nhãn [0,1]

        X = np.array(mask_images + no_mask_images)  # Ghép tất cả hình ảnh thành mảng
        y = np.array(mask_labels + no_mask_labels)  # Ghép tất cả nhãn thành mảng

        return train_test_split(X, y, test_size=0.2, random_state=42)  # Chia thành train/test với 20% test