import cv2
import numpy as np
import tensorflow as tf

model = tf.keras.models.load_model("disaster_model.h5")

categories = ["Fire", "Police", "Traffic", "Normal"]

img_path = r"TEST_IMAGE.jpg"

img = cv2.imread(img_path)
img = cv2.resize(img, (128,128))
img = img / 255.0
img = np.expand_dims(img, axis=0)

prediction = model.predict(img)

class_id = np.argmax(prediction)

print("Predicted:", categories[class_id])
print("Confidence:", np.max(prediction))