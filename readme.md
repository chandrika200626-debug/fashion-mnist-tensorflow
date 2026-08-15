# Fashion-MNIST Image Classification using TensorFlow

## Overview

This project uses TensorFlow and Keras to build a neural network that classifies Fashion-MNIST images into 10 different clothing categories.

The model takes a 28×28 grayscale image as input, flattens it into 784 pixels, and uses fully connected (Dense) layers to predict the clothing category.

## Objective

Build and train a neural network that can recognize different types of clothing from Fashion-MNIST images.

## Technologies Used

- Python
- TensorFlow
- Keras
- NumPy

## Dataset

The Fashion-MNIST dataset contains 70,000 grayscale images of clothing items.

- Training images: 60,000
- Test images: 10,000
- Image size: 28 × 28 pixels
- Number of classes: 10
- Pixel values: 0–255

### Classes

| Label | Class |
|------:|-------|
| 0 | T-shirt/Top |
| 1 | Trouser |
| 2 | Pullover |
| 3 | Dress |
| 4 | Coat |
| 5 | Sandal |
| 6 | Shirt |
| 7 | Sneaker |
| 8 | Bag |
| 9 | Ankle boot |

## Data Preprocessing

The images were normalized from the range 0–255 to 0–1 by dividing by `255.0`.

The 28×28 images were then flattened into 784 values.

```python
X_train = X_train / 255.0
X_test = X_test / 255.0

X_train = X_train.reshape(-1, 784)
X_test = X_test.reshape(-1, 784)