import os
import cv2
import numpy as np

data_path = r"G:\FYP\AI\dataset"

categories = ["Fire", "Police", "Traffic", "Normal"]

img_size = 128

images = []
labels = []

for label, category in enumerate(categories):
    folder_path = os.path.join(data_path, category)

    for img_name in os.listdir(folder_path):
        img_path = os.path.join(folder_path, img_name)

        try:
            img = cv2.imread(img_path)
            img = cv2.resize(img, (img_size, img_size))

            images.append(img)
            labels.append(label)

        except:
            pass

images = np.array(images)
labels = np.array(labels)

print("Images:", images.shape)
print("Labels:", labels.shape)