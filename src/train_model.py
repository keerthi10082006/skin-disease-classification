import os
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np

BASE_PATH = "dataset"
CSV_PATH = os.path.join(BASE_PATH, "HAM10000_metadata.csv")
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 10

print("Loading metadata...")
df = pd.read_csv(CSV_PATH)

def get_image_path(image_id):
    part1 = os.path.join(BASE_PATH, "HAM10000_images_part_1", image_id + ".jpg")
    part2 = os.path.join(BASE_PATH, "HAM10000_images_part_2", image_id + ".jpg")
    return part1 if os.path.exists(part1) else part2

df["image_path"] = df["image_id"].apply(get_image_path)

class_names = sorted(df["dx"].unique())
label_to_index = {label: idx for idx, label in enumerate(class_names)}
df["label"] = df["dx"].map(label_to_index)

df = df.sample(frac=1, random_state=42)
split = int(0.8 * len(df))
train_df = df[:split]
val_df = df[split:]

def load_image(path, label):
    image = tf.io.read_file(path)
    image = tf.image.decode_jpeg(image, channels=3)
    image = tf.image.resize(image, IMG_SIZE)
    image = tf.cast(image, tf.float32) / 255.0
    return image, label

train_ds = tf.data.Dataset.from_tensor_slices(
    (train_df["image_path"].values, train_df["label"].values)
).map(load_image).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

val_ds = tf.data.Dataset.from_tensor_slices(
    (val_df["image_path"].values, val_df["label"].values)
).map(load_image).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

model = keras.Sequential([
    layers.Conv2D(32, 3, activation='relu', input_shape=(224, 224, 3)),
    layers.MaxPooling2D(),
    layers.Conv2D(64, 3, activation='relu'),
    layers.MaxPooling2D(),
    layers.Conv2D(128, 3, activation='relu'),
    layers.MaxPooling2D(),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(len(class_names), activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

history = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS)

os.makedirs("models", exist_ok=True)
model.save("models/skin_model.h5")

print("✅ Model saved successfully.")