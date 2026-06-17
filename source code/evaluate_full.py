import os
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import pickle
import time
import cv2

from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns

# =============================
# PATH SETUP (NO RELATIVE PATHS)
# =============================
BASE = r"D:\terrainbasedspeed"

MODEL_PATH = os.path.join(BASE, "terrain_model.h5")
DATASET_PATH = os.path.join(BASE, "dataset")
HISTORY_PATH = os.path.join(BASE, "history.pkl")
GRAPH_PATH = os.path.join(BASE, "graphs")

os.makedirs(GRAPH_PATH, exist_ok=True)

print("Using dataset:", DATASET_PATH)
print("Saving outputs to:", GRAPH_PATH)

# =============================
# LOAD MODEL
# =============================
model = tf.keras.models.load_model(MODEL_PATH)

# =============================
# LOAD HISTORY (SAFE)
# =============================
if os.path.exists(HISTORY_PATH):
    with open(HISTORY_PATH, "rb") as f:
        history = pickle.load(f)
else:
    history = None
    print("⚠️ No training history found")

# =============================
# DATA LOADER
# =============================
IMG_SIZE = (224,224)

datagen = tf.keras.preprocessing.image.ImageDataGenerator(rescale=1./255)

test = datagen.flow_from_directory(
    DATASET_PATH,
    target_size=IMG_SIZE,
    batch_size=1,
    class_mode="categorical",
    shuffle=False
)

class_names = list(test.class_indices.keys())

# =============================
# PREDICTIONS
# =============================
print("Running predictions...")
y_true = test.classes
y_pred = np.argmax(model.predict(test, verbose=1), axis=1)

# =============================
# 1. CONFUSION MATRIX
# =============================
cm = confusion_matrix(y_true, y_pred)

plt.figure()
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=class_names,
            yticklabels=class_names)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.savefig(os.path.join(GRAPH_PATH, "confusion_matrix.png"))
plt.close()

# =============================
# 2. CLASSIFICATION REPORT
# =============================
report = classification_report(y_true, y_pred, target_names=class_names)

with open(os.path.join(GRAPH_PATH, "classification_report.txt"), "w") as f:
    f.write(report)

print("\n=== Classification Report ===\n")
print(report)

# =============================
# 3. ACCURACY + LOSS (IF EXISTS)
# =============================
if history:
    # Accuracy
    plt.figure()
    plt.plot(history.get('accuracy', []), label='Train')
    plt.plot(history.get('val_accuracy', []), label='Validation')
    plt.title("Accuracy")
    plt.legend()
    plt.savefig(os.path.join(GRAPH_PATH, "accuracy.png"))
    plt.close()

    # Loss
    plt.figure()
    plt.plot(history.get('loss', []), label='Train')
    plt.plot(history.get('val_loss', []), label='Validation')
    plt.title("Loss")
    plt.legend()
    plt.savefig(os.path.join(GRAPH_PATH, "loss.png"))
    plt.close()

# =============================
# 4. PRECISION / RECALL / F1
# =============================
from sklearn.metrics import precision_score, recall_score, f1_score

precision = precision_score(y_true, y_pred, average=None)
recall = recall_score(y_true, y_pred, average=None)
f1 = f1_score(y_true, y_pred, average=None)

x = np.arange(len(class_names))

plt.figure()
plt.bar(x - 0.2, precision, 0.2, label="Precision")
plt.bar(x, recall, 0.2, label="Recall")
plt.bar(x + 0.2, f1, 0.2, label="F1")

plt.xticks(x, class_names)
plt.legend()
plt.title("Precision / Recall / F1")
plt.savefig(os.path.join(GRAPH_PATH, "metrics.png"))
plt.close()

# =============================
# 5. DATASET DISTRIBUTION
# =============================
counts = [len(os.listdir(os.path.join(DATASET_PATH, c))) for c in class_names]

plt.figure()
plt.bar(class_names, counts)
plt.title("Dataset Distribution")
plt.savefig(os.path.join(GRAPH_PATH, "dataset_distribution.png"))
plt.close()

# =============================
# 6. INFERENCE SPEED TEST
# =============================
print("Testing inference speed...")

cap = cv2.VideoCapture(0)
times = []

for _ in range(30):
    ret, frame = cap.read()
    if not ret:
        break

    img = cv2.resize(frame,(224,224))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    start = time.time()
    model.predict(img, verbose=0)
    times.append(time.time() - start)

cap.release()

if times:
    avg_time = np.mean(times)
    fps = 1 / avg_time

    with open(os.path.join(GRAPH_PATH, "performance.txt"), "w") as f:
        f.write(f"Avg Inference Time: {avg_time:.4f}s\nFPS: {fps:.2f}")

    print(f"FPS: {fps:.2f}")

print("\n✅ Evaluation completed. Check 'graphs' folder.")