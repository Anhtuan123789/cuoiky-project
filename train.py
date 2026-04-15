import tensorflow as tf  # Thư viện TensorFlow cho deep learning
from tensorflow.keras.models import Sequential  # type: ignore # Model tuần tự
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout  # type: ignore # Các lớp neural network
from dataset import DatasetLoader  # Import lớp load dataset
import numpy as np  # NumPy cho mảng
import cv2  # OpenCV cho xử lý hình ảnh

class MaskDetector:  # Lớp phát hiện khẩu trang
    def __init__(self):  # Khởi tạo
        self.model = self.build_model()  # Xây dựng model
        try:
            self.model.load_weights('mask_detector_weights.h5')  # Load weights nếu có
        except:
            print("No pre-trained weights found. Training required.")  # Thông báo nếu không có

    def build_model(self):  # Hàm xây dựng kiến trúc model
        model = Sequential([  # Model tuần tự
            Conv2D(32, (3, 3), activation='relu', input_shape=(128, 128, 3)),  # Lớp Conv2D đầu tiên
            MaxPooling2D((2, 2)),  # Max pooling
            Conv2D(64, (3, 3), activation='relu'),  # Lớp Conv2D thứ hai
            MaxPooling2D((2, 2)),  # Max pooling
            Conv2D(128, (3, 3), activation='relu'),  # Lớp Conv2D thứ ba
            MaxPooling2D((2, 2)),  # Max pooling
            Flatten(),  # Flatten thành vector
            Dense(128, activation='relu'),  # Dense layer
            Dropout(0.5),  # Dropout để tránh overfitting
            Dense(2, activation='softmax')  # Output layer với 2 lớp
        ])
        model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])  # Compile model
        return model

    def preprocess_face(self, face_img):  # Hàm preprocess hình ảnh khuôn mặt
        face_img = cv2.resize(face_img, (128, 128))  # Resize
        face_img = face_img / 255.0  # Chuẩn hóa
        return np.expand_dims(face_img, axis=0)  # Thêm dimension cho batch

    def predict(self, face_img):  # Hàm dự đoán
        processed = self.preprocess_face(face_img)  # Preprocess
        prediction = self.model.predict(processed)  # Dự đoán
        class_idx = np.argmax(prediction)  # Lấy index lớp có xác suất cao nhất
        confidence = prediction[0][class_idx]  # Xác suất
        return 'Mask' if class_idx == 0 else 'No Mask', confidence  # Trả về kết quả

def train_model(data_dir):  # Hàm train model
    loader = DatasetLoader(data_dir)  # Khởi tạo loader
    X_train, X_test, y_train, y_test = loader.load_dataset()  # Load và chia dataset

    detector = MaskDetector()  # Khởi tạo detector
    detector.model.fit(X_train, y_train, epochs=10, validation_data=(X_test, y_test))  # Train model
    detector.model.save_weights('mask_detector_weights.h5')  # Lưu weights
    print("Model trained and weights saved.")  # Thông báo hoàn thành

if __name__ == "__main__":  # Nếu chạy trực tiếp
    data_dir = 'data/mask_dataset'  # Đường dẫn dataset
    train_model(data_dir)  # Train model