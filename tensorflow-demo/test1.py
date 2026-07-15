"""
TensorFlow Demo: Handwritten Digit Classification (MNIST)
-----------------------------------------------------------
This demo showcases a complete, realistic TensorFlow workflow:
  1. Loading and preprocessing data
  2. Building a Convolutional Neural Network (CNN)
  3. Training with validation
  4. Evaluating accuracy
  5. Visualizing predictions (including mistakes)
  6. Plotting training curves

Run with:  python tensorflow_demo.py
Requires:  pip install tensorflow matplotlib numpy
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt


# ---------------------------------------------------------
# 1. Load and preprocess the MNIST dataset
# ---------------------------------------------------------
try:
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
except Exception:
    # Fallback for offline/sandboxed environments without internet access:
    # uses scikit-learn's bundled digit dataset (no download required).
    print("Could not download MNIST (no internet access) - falling back to "
          "scikit-learn's bundled digits dataset instead.\n")
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split

    digits = load_digits()  # 8x8 images, 10 classes, ~1800 samples total
    X = digits.images
    y = digits.target
    x_train, x_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

# Normalize pixel values to [0, 1] (using the data's own max, since MNIST is
# 0-255 while the scikit-learn fallback is 0-16) and add a channel dimension.
pixel_max = x_train.max()
x_train = x_train.astype("float32") / pixel_max
x_test = x_test.astype("float32") / pixel_max
x_train = np.expand_dims(x_train, -1)  # shape: (N, H, W, 1)
x_test = np.expand_dims(x_test, -1)

print(f"Training samples: {x_train.shape[0]}")
print(f"Test samples:     {x_test.shape[0]}")
print(f"Image shape:      {x_train.shape[1:]}\n")

# ---------------------------------------------------------
# 2. Build a small CNN
# ---------------------------------------------------------
input_shape = x_train.shape[1:]  # e.g. (28, 28, 1) for MNIST

model = keras.Sequential([
    keras.Input(shape=input_shape),
    layers.Conv2D(32, kernel_size=3, activation="relu", padding="same"),
    layers.MaxPooling2D(pool_size=2),
    layers.Conv2D(64, kernel_size=3, activation="relu", padding="same"),
    layers.MaxPooling2D(pool_size=2),
    layers.Flatten(),
    layers.Dropout(0.5),
    layers.Dense(10, activation="softmax"),
], name="mnist_cnn")

model.summary()

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

# ---------------------------------------------------------
# 3. Train the model
# ---------------------------------------------------------
EPOCHS = 5
BATCH_SIZE = 128

history = model.fit(
    x_train, y_train,
    batch_size=BATCH_SIZE,
    epochs=EPOCHS,
    validation_split=0.1,
    verbose=2,
)
# ---------------------------------------------------------
# 4. Evaluate on the test set
# ---------------------------------------------------------
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
print(f"\nTest accuracy: {test_acc:.4f}")
print(f"Test loss:     {test_loss:.4f}")

# ---------------------------------------------------------
# 5. Visualize: training curves + sample predictions
# ---------------------------------------------------------
predictions = model.predict(x_test, verbose=0)
predicted_labels = np.argmax(predictions, axis=1)

fig, axes = plt.subplots(2, 3, figsize=(12, 8))
# -- Training/validation accuracy curve --
axes[0, 0].plot(history.history["accuracy"], label="train")
axes[0, 0].plot(history.history["val_accuracy"], label="validation")
axes[0, 0].set_title("Accuracy over epochs")
axes[0, 0].set_xlabel("Epoch")
axes[0, 0].set_ylabel("Accuracy")
axes[0, 0].legend()
# -- Training/validation loss curve --
axes[0, 1].plot(history.history["loss"], label="train")
axes[0, 1].plot(history.history["val_loss"], label="validation")
axes[0, 1].set_title("Loss over epochs")
axes[0, 1].set_xlabel("Epoch")
axes[0, 1].set_ylabel("Loss")
axes[0, 1].legend()
# -- Confusion-style summary: per-class accuracy --
class_acc = []
for digit in range(10):
    mask = y_test == digit
    class_acc.append(np.mean(predicted_labels[mask] == digit))
axes[0, 2].bar(range(10), class_acc, color="steelblue")
axes[0, 2].set_title("Per-digit accuracy")
axes[0, 2].set_xlabel("Digit")
axes[0, 2].set_ylabel("Accuracy")
axes[0, 2].set_xticks(range(10))
# -- Sample correct predictions --
correct_idx = np.where(predicted_labels == y_test)[0][:3]
for i, idx in enumerate(correct_idx):
    axes[1, i].imshow(x_test[idx].squeeze(), cmap="gray")
    axes[1, i].set_title(
        f"Predicted: {predicted_labels[idx]} (correct)",
        color="green"
    )
    axes[1, i].axis("off")
plt.tight_layout()
plt.savefig("tensorflow_demo_results.png", dpi=120)
print("\nSaved visualization to tensorflow_demo_results.png")
# -- Show a few misclassified examples in the console too --
wrong_idx = np.where(predicted_labels != y_test)[0]
print(f"\nMisclassified {len(wrong_idx)} / {len(y_test)} test images.")
if len(wrong_idx) > 0:
    for idx in wrong_idx[:5]:
        print(f"  True: {y_test[idx]}  Predicted: {predicted_labels[idx]}")