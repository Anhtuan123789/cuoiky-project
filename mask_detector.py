import tensorflow as tf
from tensorflow import keras # pyright: ignore[reportMissingModuleSource]
from tensorflow.keras.models import Sequential # type: ignore
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout # type: ignore
import cv2
import numpy as np

class MaskDetector:
    def __init__(self):
        self.model = self.build_model()
        # Load pre-trained weights if available, else train
        try:
            self.model.load_weights('mask_detector_weights.h5')
        except:
            print("No pre-trained weights found. Please train the model first.")

    def build_model(self):
        model = Sequential([
            Conv2D(32, (3, 3), activation='relu', input_shape=(128, 128, 3)),
            MaxPooling2D((2, 2)),
            Conv2D(64, (3, 3), activation='relu'),
            MaxPooling2D((2, 2)),
            Conv2D(128, (3, 3), activation='relu'),
            MaxPooling2D((2, 2)),
            Flatten(),
            Dense(128, activation='relu'),
            Dropout(0.5),
            Dense(2, activation='softmax')  # 2 classes: mask, no mask
        ])
        model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
        return model

    def preprocess_face(self, face_img):
        face_img = cv2.resize(face_img, (128, 128))
        face_img = face_img / 255.0
        return np.expand_dims(face_img, axis=0)

    def predict(self, face_img):
        processed = self.preprocess_face(face_img)
        prediction = self.model.predict(processed)
        class_idx = np.argmax(prediction)
        confidence = prediction[0][class_idx]
        return 'Mask' if class_idx == 0 else 'No Mask', confidence