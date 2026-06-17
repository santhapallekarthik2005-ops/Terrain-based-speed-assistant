import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os
import pickle

BASE = r"D:\terrainbasedspeed"
DATASET = os.path.join(BASE, "dataset")

MODEL_PATH = os.path.join(BASE, "terrain_model.h5")
HISTORY_PATH = os.path.join(BASE, "history.pkl")
CLASS_PATH = os.path.join(BASE, "class_indices.pkl")

IMG_SIZE = (224,224)
BATCH = 16

datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True
)

train = datagen.flow_from_directory(
    DATASET,
    target_size=IMG_SIZE,
    batch_size=BATCH,
    class_mode="categorical",
    subset="training"
)

val = datagen.flow_from_directory(
    DATASET,
    target_size=IMG_SIZE,
    batch_size=BATCH,
    class_mode="categorical",
    subset="validation"
)

# Save class mapping (critical)
with open(CLASS_PATH, "wb") as f:
    pickle.dump(train.class_indices, f)

base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224,224,3),
    include_top=False,
    weights="imagenet"
)

for layer in base_model.layers:
    layer.trainable = False

x = tf.keras.layers.GlobalAveragePooling2D()(base_model.output)
x = tf.keras.layers.Dense(128, activation="relu")(x)
output = tf.keras.layers.Dense(train.num_classes, activation="softmax")(x)

model = tf.keras.Model(base_model.input, output)

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

history = model.fit(train, validation_data=val, epochs=10)

model.save(MODEL_PATH.replace(".h5", ".keras"))

with open(HISTORY_PATH, "wb") as f:
    pickle.dump(history.history, f)

print("✅ Training complete")