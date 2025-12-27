import cv2
import numpy as np
import joblib
import pandas as pd  
from pathlib import Path
from tmpextraction import extract_features

typesLabelsDict = {
    0: 'glass',
    1: 'paper',
    2: 'cardboard',
    3: 'plastic',
    4: 'metal',
    5: 'trash',
    6: 'unknown'
}

def predict(dataFilePath, bestModelPath, scalerPath="scaler.pkl",
            output_excel="predictions.xlsx"):   

    distance_threshold = 50
    dataPath = Path(dataFilePath)
    if not dataPath.exists() or not dataPath.is_dir():
        raise ValueError(f"Invalid folder path: {dataFilePath}")

    model = joblib.load(bestModelPath)
    scaler = joblib.load(scalerPath)

    X = []
    image_names = []  

    img_paths = list(dataPath.glob("*.jpg"))

    for imgPath in img_paths:
        img = cv2.imread(str(imgPath))
        if img is not None:
            features = extract_features(img)
            X.append(features)
            image_names.append(imgPath.name)  #  SAVE IMAGE NAME

    if not X:
        return []

    X = np.array(X)
    X = scaler.transform(X)

    # ===== KNN =====
    if hasattr(model, "kneighbors"):
        distances, _ = model.kneighbors(X)
        mean_dist = distances.mean(axis=1)
        preds = model.predict(X)
        preds[mean_dist > distance_threshold] = 6  # Unknown

    # ===== SVM / Others =====
    else:
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(X)
            max_probs = np.max(probs, axis=1)
            preds = np.argmax(probs, axis=1)
            preds[max_probs < 0.5] = 6  # Unknown
        else:
            preds = model.predict(X)

    # ===== SAVE TO EXCEL ===== 
    predicted_labels = [typesLabelsDict[p] for p in preds]

    df = pd.DataFrame({
        "ImageName": image_names,
        "predictedlabel": predicted_labels
    })

    df.to_excel(output_excel, index=False)
    print(f"Predictions saved to {output_excel}")

    return preds.tolist()


# ===== Example usage =====
preds = predict(
    dataFilePath="../hidden_dataset",
    bestModelPath="svm_model.pkl",
    output_excel="submission.xlsx"   
)

print(preds)