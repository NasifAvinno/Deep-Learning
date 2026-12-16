import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow import keras
from tensorflow.keras import layers, models
from sklearn.metrics import classification_report, confusion_matrix

# Load the Fashion-MNIST dataset
(x_train, y_train), (x_test, y_test) = keras.datasets.fashion_mnist.load_data()

print("Training data shape:", x_train.shape, y_train.shape)
print("Testing data shape:", x_test.shape, y_test.shape)

idx_to_lebel = {
    0: "T-shirt/top",
    1: "Trouser",
    2: "Pullover",
    3: "Dress",
    4: "Coat",
    5: "Sandal",
    6: "Shirt",
    7: "Sneaker",
    8: "Bag",
    9: "Ankle boot"
}

# Visualize some sample images from the dataset
plt.figure(figsize=(9, 9))

for i in range(9):
    plt.subplot(3, 3, i + 1)
    plt.imshow(x_train[i], cmap='gray')
    plt.title(idx_to_lebel[y_train[i]])
    plt.axis('off')

plt.tight_layout()
plt.show()

print("Training data shape before flattening:", x_train.shape, y_train.shape)
print("Testing data shape before flattening:", x_test.shape, y_test.shape)

x_train = x_train.astype('float32').reshape(60000, 28 * 28)
x_test = x_test.astype('float32').reshape(10000, 28 * 28)

print("Training data shape after flattening:", x_train.shape, y_train.shape)
print("Testing data shape after flattening:", x_test.shape, y_test.shape)

print(f"Pixel value range before normalization: min={x_train.min()}, max={x_train.max()}")

x_train = x_train / 255.0
x_test = x_test / 255.0

print(f"Pixel value range after normalization: min={x_train.min()}, max={x_train.max()}")

# Build the neural network
model = models.Sequential([
    layers.Input(shape=(784,)),

    layers.Dense(128),
    layers.BatchNormalization(),
    layers.LeakyReLU(negative_slope=0.01),

    layers.Dense(64),
    layers.BatchNormalization(),
    layers.LeakyReLU(negative_slope=0.01),

    layers.Dense(10, activation='softmax')
])

# Visualize the neural network
keras.utils.plot_model(
    model,
    to_file='neural_network_plot.png',
    show_shapes=True,
    show_dtype=False,
    show_layer_names=True,
    rankdir='LR',
    show_layer_activations=True
)

# compile model
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# Train the model
history = model.fit(
    x_train, y_train,
    epochs=10,
    batch_size=128,
    validation_split=0.2
)

# Training visualization
# Accuracy and Loss
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Accuracy
axes[0].plot(history.history['accuracy'], label='Training Accuracy')
axes[0].plot(history.history['val_accuracy'], label='Validation Accuracy')
axes[0].set_title('Model Accuracy')
axes[0].set_xlabel('Epochs')
axes[0].set_ylabel('Accuracy')
axes[0].legend()

# Loss
axes[1].plot(history.history['loss'], label='Training Loss')
axes[1].plot(history.history['val_loss'], label='Validation Loss')
axes[1].set_title('Model Loss')
axes[1].set_xlabel('Epochs')
axes[1].set_ylabel('Loss')
axes[1].legend()

plt.tight_layout()
plt.show()

# Prediction visualization
predictions = model.predict(x_test)
y_pred = np.argmax(predictions, axis=1)

plt.figure(figsize=(10, 6))

for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(x_test[i].reshape(28, 28), cmap='gray')
    plt.title(
        f"Pred: {idx_to_lebel[y_pred[i]]}\nTrue: {idx_to_lebel[y_test[i]]}"
    )
    plt.axis('off')

plt.tight_layout()
plt.show()

# Evaluate the model
test_loss, test_accuracy = model.evaluate(x_test, y_test)

print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy:.4f}")
print(f"Test Accuracy Percentage: {test_accuracy * 100:.2f}%")

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=list(idx_to_lebel.values())
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Error analysis
import seaborn as sns

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(10, 8))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=list(idx_to_lebel.values()),
    yticklabels=list(idx_to_lebel.values())
)

plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)

plt.tight_layout()
plt.show()

