import os
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras import models, layers
import tensorflowjs as tfjs

print("Starting Model Training Pipeline...")

# 1. Download/Load the Dataset
# We use the famous Sign Language MNIST dataset (28x28 grayscale images of ASL alphabet)
TRAIN_URL = "https://raw.githubusercontent.com/gurpreet0610/sign_language_CNN/master/sign-language-mnist/sign_mnist_train.csv"
TEST_URL = "https://raw.githubusercontent.com/gurpreet0610/sign_language_CNN/master/sign-language-mnist/sign_mnist_test.csv"

print(f"Downloading training data from: {TRAIN_URL}")
train_df = pd.read_csv(TRAIN_URL)
print(f"Downloading testing data from: {TEST_URL}")
test_df = pd.read_csv(TEST_URL)

# 2. Preprocess Data
# The dataset has a 'label' column (0-25) and 784 pixel columns (28x28)
y_train = train_df['label'].values
x_train = train_df.drop('label', axis=1).values
x_train = x_train.reshape(-1, 28, 28, 1) / 255.0

y_test = test_df['label'].values
x_test = test_df.drop('label', axis=1).values
x_test = x_test.reshape(-1, 28, 28, 1) / 255.0

print(f"Training Data Shape: {x_train.shape}")

# 3. Build the 2D CNN Architecture
print("Compiling CNN Architecture...")
model = models.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
    layers.MaxPooling2D((2, 2)),
    
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.2),
    
    # 26 classes for A-Z
    layers.Dense(26, activation='softmax')
])

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# 4. Train the Model
print("Training the CNN...")
model.fit(x_train, y_train, epochs=5, batch_size=64, validation_data=(x_test, y_test))

# 5. Export to Web App format using TensorFlow.js
export_path = os.path.join(os.path.dirname(__file__), 'public', 'model')
os.makedirs(export_path, exist_ok=True)

print(f"Exporting model to {export_path}...")
tfjs.converters.save_keras_model(model, export_path)

print("\nSuccess! The model (model.json and group1-shard1of1.bin) is now ready to be used by the web app.")
