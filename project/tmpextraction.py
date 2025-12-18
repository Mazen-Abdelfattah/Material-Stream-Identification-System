from keras.applications import MobileNetV2 # Lightweight CNN architecture
from keras.applications.mobilenet_v2 import preprocess_input
from keras.utils import img_to_array
import cv2
import numpy as np


mobilenet = MobileNetV2(weights="imagenet", include_top=False, pooling="avg")

def extract_features(img):
    img = cv2.resize(img, (224, 224))
    img = img.astype("float32")
    img = preprocess_input(img)
    input_img = np.expand_dims(img, axis=0) # Add batch dimension (Neural networks expect batch input)

    features = mobilenet.predict(input_img)[0]
    return features
