import cv2
import numpy as np
import tensorflow as tf

model = tf.keras.models.load_model("disaster_model.h5")

categories = ["Fire", "Police", "Traffic", "Normal"]

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()

    if not ret:
        continue

    img = cv2.resize(frame, (128,128))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img, verbose=0)
    class_id = np.argmax(prediction)
    confidence = np.max(prediction)

    label = "Normal Scene"
    action = "No Action"

    if confidence > 0.70:
        result = categories[class_id]

        if result == "Police":
            label = "Crime Detected"
            action = "CALL POLICE"

        elif result == "Fire":
            label = "Fire Detected"
            action = "CALL FIRE BRIGADE"

        elif result == "Traffic":
            label = "Accident Detected"
            action = "CALL TRAFFIC POLICE"

    cv2.putText(frame, label, (30,50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    cv2.putText(frame, action, (30,100),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)

    cv2.imshow("CCTV AI SYSTEM", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()