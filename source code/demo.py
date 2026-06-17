import cv2
import numpy as np
import tensorflow as tf
import pickle
import os
from collections import deque

BASE = r"D:\terrainbasedspeed"

MODEL_PATH = os.path.join(BASE, "terrain_model.keras")
CLASS_PATH = os.path.join(BASE, "class_indices.pkl")

model = tf.keras.models.load_model(MODEL_PATH)

with open(CLASS_PATH, "rb") as f:
    class_indices = pickle.load(f)

classes = {v:k for k,v in class_indices.items()}

speed_map = {
    "smooth": 60,
    "pothole": 20
}

CONF = 0.7
buffer = deque(maxlen=5)

# Camera fix for Windows
cap = cv2.VideoCapture(1)
if not cap.isOpened():
    cap = cv2.VideoCapture(17, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("Camera error")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape

    crop = frame[h//2-150:h//2+150, w//2-150:w//2+150]

    cv2.rectangle(frame,
                  (w//2-150, h//2-150),
                  (w//2+150, h//2+150),
                  (0,255,0),2)

    img = cv2.resize(crop,(224,224))
    img = img / 255.0
    img = np.expand_dims(img,axis=0)

    pred = model.predict(img, verbose=0)
    conf = np.max(pred)
    idx = np.argmax(pred)

    if conf > CONF:
        buffer.append(idx)
    else:
        buffer.append(None)

    if buffer.count(None) < len(buffer):
        valid = [x for x in buffer if x is not None]
        final = max(set(valid), key=valid.count)

        terrain = classes[final]
        speed = speed_map.get(terrain, "--")
    else:
        terrain = "Unknown"
        speed = "--"

    text = f"{terrain} | {speed} km/h | {conf:.2f}"

    cv2.putText(frame, text, (20,40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,(0,255,0),2)

    cv2.imshow("Terrain System", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()