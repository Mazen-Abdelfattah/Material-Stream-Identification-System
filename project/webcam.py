import cv2
import numpy as np
import joblib
from skimage.feature import hog

from tmpextraction import extract_features

model = joblib.load("knn_model.pkl")


cap = cv2.VideoCapture(0)
labels = ["Glass", "Paper", "Cardboard", "Plastic", "Metal", "Trash", "Unknown"]

while True:
    ret,frame= cap.read()
    if not ret:
        break

    features = extract_features(frame).reshape(1, -1)

    pred = model.predict(features)[0]
        
    distances, _ = model.kneighbors(features)
    mean_dist = np.mean(distances)

    # not working    
    # if mean_dist > .5:
    #     pred = 6          

    class_name = labels[pred]

    cv2.putText(frame, f"Prediction: {class_name}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,255,0), 2)

    cv2.imshow("Material Classifier - Real Time", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()