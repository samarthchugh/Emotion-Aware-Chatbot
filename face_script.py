import cv2
import numpy as np
import time
from collections import deque
import tensorflow as tf
from tensorflow import keras

# -----------------------------
# 1. Load Model
# -----------------------------
model = keras.models.load_model("EmotionAwareModel.keras")

# Emotion classes (same order as training)
emotion_labels = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]

# -----------------------------
# 2. Load Haarcascade
# -----------------------------
face_detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# -----------------------------
# 3. Smoothing - store last N predictions
# -----------------------------
last_preds = deque(maxlen=7)   # smoothing window

# -----------------------------
# 4. FPS calculation
# -----------------------------
prev_time = time.time()
fps = 0

# -----------------------------
# 5. Webcam
# -----------------------------
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Resize frame for faster processing (FPS optimization)
    small_frame = cv2.resize(frame, (640, 480))

    gray = cv2.cvtColor(small_frame, cv2.COLOR_BGR2GRAY)

    # Face detection
    faces = face_detector.detectMultiScale(gray, 1.3, 5)

    # If face found
    for (x, y, w, h) in faces:

        roi_gray = gray[y:y+h, x:x+w]

        # Preprocess exactly like training
        roi_gray = cv2.resize(roi_gray, (48, 48))
        roi_gray = roi_gray.reshape(48, 48, 1).astype("float32")

        # Convert numpy → tensor
        roi_tensor = tf.convert_to_tensor(roi_gray)

        # Convert grayscale → RGB
        roi_rgb = tf.image.grayscale_to_rgb(roi_tensor)

        # Add batch dimension : (1, 48, 48, 3)
        roi_rgb = tf.expand_dims(roi_rgb, axis=0)

        # Predict
        pred = model.predict(roi_rgb, verbose=0)
        emotion_id = np.argmax(pred)

        # Add to smoothing queue
        last_preds.append(emotion_id)

        # Smoothed prediction (mode)
        stable_emotion = max(set(last_preds), key=last_preds.count)

        # Draw
        cv2.rectangle(small_frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(small_frame, emotion_labels[stable_emotion], (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

    # -----------------------------
    # FPS Calculation
    # -----------------------------
    curr_time = time.time()
    fps = 1 / (curr_time - prev_time)
    prev_time = curr_time
    
    cv2.putText(small_frame, f"FPS: {int(fps)}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    # Show frame
    cv2.imshow("Real-Time Emotion Detection", small_frame)

    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
