import cv2  # Thư viện OpenCV cho xử lý video và hình ảnh
import numpy as np  # NumPy cho xử lý mảng
import math  # Thư viện math cho tính toán
import tensorflow as tf  # TensorFlow cho deep learning
from tensorflow.keras.models import Sequential  # type: ignore # Model tuần tự
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout  # type: ignore # Các lớp neural network

class PersonDetector:  # Lớp phát hiện người sử dụng YOLO
    def __init__(self):  # Khởi tạo detector
        self.net = cv2.dnn.readNet("yolov3.weights", "yolov3.cfg")  # Load model YOLO
        with open("coco.names", "r") as f:  # Đọc danh sách lớp
            self.classes = f.read().strip().split("\n")  # Lưu danh sách lớp

        self.output_layers = self.net.getUnconnectedOutLayersNames()  # Lấy output layers
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')  # Load Haar cascade cho face detection

    def detect(self, frame):  # Hàm phát hiện người trong frame
        height, width = frame.shape[:2]  # Lấy kích thước frame

        blob = cv2.dnn.blobFromImage(frame, 1/255.0, (416, 416), swapRB=True)  # Tạo blob từ frame
        self.net.setInput(blob)  # Đặt input cho network
        outputs = self.net.forward(self.output_layers)  # Forward pass

        boxes = []  # Danh sách bounding boxes

        for output in outputs:  # Duyệt qua outputs
            for detection in output:  # Duyệt qua detections
                scores = detection[5:]  # Lấy scores từ detection
                class_id = np.argmax(scores)  # Lấy class_id có score cao nhất
                confidence = scores[class_id]  # Lấy confidence

                if self.classes[class_id] == "person" and confidence > 0.5:  # Nếu là person và confidence > 0.5
                    center_x = int(detection[0] * width)  # Tính center_x
                    center_y = int(detection[1] * height)  # Tính center_y
                    w = int(detection[2] * width)  # Tính width
                    h = int(detection[3] * height)  # Tính height

                    x = int(center_x - w / 2)  # Tính x
                    y = int(center_y - h / 2)  # Tính y

                    boxes.append((x, y, w, h))  # Thêm box vào danh sách

        return boxes  # Trả về danh sách boxes

    def detect_faces(self, frame):  # Hàm phát hiện khuôn mặt
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)  # Chuyển sang grayscale
        faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))  # Phát hiện faces
        return faces  # Trả về danh sách faces

class MaskDetector:  # Lớp phát hiện khẩu trang
    def __init__(self):  # Khởi tạo
        self.model = self.build_model()  # Xây dựng model
        try:
            self.model.load_weights('mask_detector_weights.h5')  # Load weights nếu có
        except:
            print("No pre-trained weights found. Please train the model first.")  # Thông báo nếu không có

    def build_model(self):  # Hàm xây dựng model
        model = Sequential([  # Model tuần tự
            Conv2D(32, (3, 3), activation='relu', input_shape=(128, 128, 3)),  # Conv layer đầu
            MaxPooling2D((2, 2)),  # Max pooling
            Conv2D(64, (3, 3), activation='relu'),  # Conv layer thứ hai
            MaxPooling2D((2, 2)),  # Max pooling
            Conv2D(128, (3, 3), activation='relu'),  # Conv layer thứ ba
            MaxPooling2D((2, 2)),  # Max pooling
            Flatten(),  # Flatten
            Dense(128, activation='relu'),  # Dense layer
            Dropout(0.5),  # Dropout
            Dense(2, activation='softmax')  # Output layer
        ])
        model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])  # Compile
        return model

    def preprocess_face(self, face_img):  # Preprocess hình ảnh khuôn mặt
        face_img = cv2.resize(face_img, (128, 128))  # Resize
        face_img = face_img / 255.0  # Chuẩn hóa
        return np.expand_dims(face_img, axis=0)  # Thêm batch dimension

    def predict(self, face_img):  # Dự đoán có khẩu trang hay không
        processed = self.preprocess_face(face_img)  # Preprocess
        prediction = self.model.predict(processed)  # Dự đoán
        class_idx = np.argmax(prediction)  # Lấy class
        confidence = prediction[0][class_idx]  # Lấy confidence
        return 'Mask' if class_idx == 0 else 'No Mask', confidence  # Trả về kết quả

class DistanceCalculator:  # Lớp tính toán khoảng cách xã hội
    def __init__(self, focal_length=615, real_height=170):  # Khởi tạo với focal length và chiều cao thực
        self.focal_length = focal_length  # Focal length của camera
        self.real_height = real_height  # Chiều cao thực của người (cm)

    def calculate_distance(self, box_height_pixels):  # Tính khoảng cách từ bounding box height
        if box_height_pixels == 0:  # Tránh chia cho 0
            return float('inf')  # Trả về vô cực
        distance = (self.real_height * self.focal_length) / box_height_pixels  # Công thức tính khoảng cách
        return distance / 100  # Chuyển sang mét

    def check_social_distance(self, boxes, threshold=2.0):  # Kiểm tra vi phạm khoảng cách
        violations = []  # Danh sách vi phạm
        centers = [(x + w/2, y + h/2) for x, y, w, h in boxes]  # Tính center của mỗi box
        for i in range(len(centers)):  # Duyệt qua từng cặp
            for j in range(i+1, len(centers)):
                dist_pixels = math.sqrt((centers[i][0] - centers[j][0])**2 + (centers[i][1] - centers[j][1])**2)  # Khoảng cách pixel
                avg_height = (boxes[i][3] + boxes[j][3]) / 2  # Chiều cao trung bình
                dist_meters = self.calculate_distance(avg_height)  # Tính khoảng cách mét
                if dist_meters < threshold:  # Nếu nhỏ hơn ngưỡng
                    violations.append((i, j, dist_meters))  # Thêm vi phạm
        return violations  # Trả về danh sách vi phạm

def main():  # Hàm chính chạy hệ thống giám sát
    person_detector = PersonDetector()  # Khởi tạo detector người
    mask_detector = MaskDetector()  # Khởi tạo detector khẩu trang
    distance_calculator = DistanceCalculator()  # Khởi tạo calculator khoảng cách

    cap = cv2.VideoCapture(0)  # Mở camera (0 là camera mặc định)
    if not cap.isOpened():  # Kiểm tra camera đã mở hay chưa
        print("Không mở được camera. Hãy kiểm tra camera và thử lại.")
        return

    while True:  # Vòng lặp chính
        ret, frame = cap.read()  # Đọc frame từ camera
        if not ret:  # Nếu không đọc được
            print("Không đọc được frame từ camera.")
            break  # Thoát vòng lặp

        person_boxes = person_detector.detect(frame)  # Phát hiện người
        faces = person_detector.detect_faces(frame)  # Phát hiện khuôn mặt

        mask_status = []  # Danh sách trạng thái khẩu trang
        for (x, y, w, h) in faces:  # Duyệt qua từng khuôn mặt
            face_img = frame[y:y+h, x:x+w]  # Cắt hình khuôn mặt
            if face_img.size == 0:  # Nếu hình rỗng
                continue  # Bỏ qua
            status, confidence = mask_detector.predict(face_img)  # Dự đoán khẩu trang
            mask_status.append((x, y, w, h, status, confidence))  # Thêm vào danh sách

        violations = distance_calculator.check_social_distance(person_boxes)  # Kiểm tra vi phạm khoảng cách

        for (x, y, w, h) in person_boxes:  # Vẽ bounding box cho người
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)  # Vẽ hình chữ nhật xanh
            cv2.putText(frame, 'Person', (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)  # Ghi text

        for (x, y, w, h, status, conf) in mask_status:  # Vẽ bounding box cho khuôn mặt
            color = (0, 255, 0) if status == 'Mask' else (0, 0, 255)  # Màu xanh nếu đeo khẩu trang, đỏ nếu không
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)  # Vẽ hình chữ nhật
            cv2.putText(frame, f'{status} ({conf:.2f})', (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)  # Ghi text với confidence

        for i, j, dist in violations:  # Vẽ vi phạm khoảng cách
            box1 = person_boxes[i]  # Box người thứ nhất
            box2 = person_boxes[j]  # Box người thứ hai
            cv2.line(frame, (box1[0]+box1[2]//2, box1[1]+box1[3]//2), (box2[0]+box2[2]//2, box2[1]+box2[3]//2), (0, 0, 255), 2)  # Vẽ đường đỏ
            cv2.putText(frame, f'Violation: {dist:.2f}m', (box1[0], box1[1]-30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)  # Ghi text vi phạm

        cv2.imshow('Safety Monitoring', frame)  # Hiển thị frame

        if cv2.waitKey(1) & 0xFF == ord('q'):  # Nếu nhấn 'q'
            break  # Thoát vòng lặp

    cap.release()  # Giải phóng camera
    cv2.destroyAllWindows()  # Đóng cửa sổ

if __name__ == "__main__":  # Nếu chạy file này trực tiếp
    main()  # Chạy hàm main