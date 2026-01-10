# =========================================================
# Garbage Classification (High-Accuracy Version - 5 Classes)
# =========================================================

import os
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from sklearn.utils.class_weight import compute_class_weight

# -----------------------------
# Dataset Path
# -----------------------------
dataset_path = r"C:\garbage\Garbage"

if not os.path.exists(dataset_path):
    raise FileNotFoundError(f"❌ Dataset path not found: {dataset_path}")

print(f"✅ Dataset found at: {dataset_path}")

# -----------------------------
# Data Augmentation
# -----------------------------
img_size = (224, 224)
batch_size = 32

datagen = ImageDataGenerator(
    rescale=1.0/255,
    rotation_range=30,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.3,
    zoom_range=0.3,
    brightness_range=[0.6, 1.4],
    horizontal_flip=True,
    fill_mode='nearest',
    validation_split=0.2
)

train_data = datagen.flow_from_directory(
    dataset_path,
    target_size=img_size,
    batch_size=batch_size,
    class_mode='categorical',
    subset='training'
)

val_data = datagen.flow_from_directory(
    dataset_path,
    target_size=img_size,
    batch_size=batch_size,
    class_mode='categorical',
    subset='validation'
)

# -----------------------------
# Save Class Labels
# -----------------------------
class_labels = list(train_data.class_indices.keys())
with open("class_labels.json", "w") as f:
    json.dump(class_labels, f)
print(f"✅ Class labels saved: {class_labels}")

# -----------------------------
# Compute Class Weights
# -----------------------------
class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(train_data.classes),
    y=train_data.classes
)
class_weights = dict(enumerate(class_weights))
print("⚖️ Class Weights:", class_weights)

# -----------------------------
# Transfer Learning Model (MobileNetV2)
# -----------------------------
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights='imagenet'
)
base_model.trainable = False  # freeze pretrained layers

model = tf.keras.Sequential([
    base_model,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dropout(0.4),
    tf.keras.layers.Dense(256, activation='relu'),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(len(class_labels), activation='softmax')
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0003),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# -----------------------------
# Callbacks
# -----------------------------
callbacks = [
    EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True),
    ReduceLROnPlateau(monitor='val_loss', factor=0.3, patience=3, min_lr=1e-6, verbose=1),
    ModelCheckpoint("best_model.h5", monitor="val_accuracy", save_best_only=True, verbose=1)
]

# -----------------------------
# Train Model
# -----------------------------
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=25,
    class_weight=class_weights,
    callbacks=callbacks
)

# -----------------------------
# Evaluate Model
# -----------------------------
val_loss, val_acc = model.evaluate(val_data)
print(f"✅ Final Validation Accuracy: {val_acc * 100:.2f}%")

# -----------------------------
# Save Final Model
# -----------------------------
model.save("garbage_classification_model.h5")
print("💾 Model saved successfully as 'garbage_classification_model.h5'")
