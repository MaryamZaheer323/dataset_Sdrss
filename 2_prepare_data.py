import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical

from 1_load_data import images, labels

images = images / 255.0
labels = to_categorical(labels, num_classes=4)

X_train, X_test, y_train, y_test = train_test_split(
    images, labels, test_size=0.2, random_state=42
)

print("Train:", X_train.shape)
print("Test:", X_test.shape)