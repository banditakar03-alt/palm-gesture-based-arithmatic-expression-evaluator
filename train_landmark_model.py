import os
import numpy as np
import tensorflow as tf

# ---------------- LOAD DATA ----------------
data = []
labels = []

dataset_path = "landmark_data"
class_names = sorted(os.listdir(dataset_path))

for label_index, label in enumerate(class_names):
    folder_path = os.path.join(dataset_path, label)

    for file in os.listdir(folder_path):
        file_path = os.path.join(folder_path, file)
        landmarks = np.load(file_path)

        # -------- NORMALIZATION --------
        wrist_x = landmarks[0]
        wrist_y = landmarks[1]

        normalized = []

        for i in range(0, 42, 2):
            normalized.append(landmarks[i] - wrist_x)
            normalized.append(landmarks[i+1] - wrist_y)

        normalized = np.array(normalized)

        max_value = np.max(np.abs(normalized))
        if max_value != 0:
            normalized = normalized / max_value

        data.append(normalized)
        labels.append(label_index)

data = np.array(data)
labels = np.array(labels)

print("Total samples:", len(data))
print("Classes:", class_names)

# ---------------- SHUFFLE DATA ----------------
indices = np.arange(len(data))
np.random.shuffle(indices)

data = data[indices]
labels = labels[indices]

# ---------------- ONE HOT ENCODE ----------------
num_classes = len(class_names)
labels = tf.keras.utils.to_categorical(labels, num_classes)

# ---------------- TRAIN TEST SPLIT ----------------
split = int(0.8 * len(data))

X_train = data[:split]
y_train = labels[:split]

X_test = data[split:]
y_test = labels[split:]

# ---------------- MODEL ----------------
model = tf.keras.Sequential([
    tf.keras.layers.Dense(128, activation='relu', input_shape=(42,)),
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dense(num_classes, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# ---------------- TRAIN ----------------
model.fit(X_train, y_train, epochs=30, validation_data=(X_test, y_test))

# ---------------- SAVE ----------------
model.save("landmark_model.h5")
np.save("label_classes.npy", class_names)

print("✅ Landmark Model Trained Successfully!")
