import cv2
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import StandardScaler
import joblib

# from extractFeatures import extract_features
from tmpextraction import extract_features

USE_AUGMENTED = True

datasetPath= Path("dataset")
augmentatedDatasetPath = Path("augmented_dataset")
#saved models
featuresFile = "features_dataset.pkl"
knnModelFile = "knn_model.pkl"            
svmModelFile = "svm_model.pkl"          
scalerFile = "scaler.pkl"   

typesLabelsDict = {
    'glass' : 0,
    'paper' : 1,
    'cardboard' : 2,
    'plastic': 3,
    'metal' : 4,
    'trash' : 5,
    'unknown' : 6,
}

def loadImages(path):
    X = []
    y= []
    for typeName,label in typesLabelsDict.items():
        imgPaths = list(path.glob(f"{typeName}/*.jpg"))
        for imgPath in imgPaths:
            img=cv2.imread(str(imgPath))
            if img is not None:
                features = extract_features(img)
                X.append(features)
                y.append(label)
    return np.array(X),np.array(y)


#if we already extracted features before then use it if not then extract and save
if Path(featuresFile).exists():
    print("Loading saved features...")
    X, y = joblib.load(featuresFile)
else:
    print("Extracting features from dataset...")
    X, y = loadImages(datasetPath)
    
    if USE_AUGMENTED:
        X_aug, y_aug = loadImages(augmentatedDatasetPath)
        X = np.vstack([X, X_aug])
        y = np.hstack([y, y_aug])
    
    # Save features for future runs
    joblib.dump((X, y), featuresFile)
    print(f"Features saved to {featuresFile}")

# print(f"Total samples: {len(y)}")


#not sure if we should do this or not and if its right or not
def predict_with_rejection(model, X, threshold=0.55):

    probs = model.predict_proba(X)        
    max_probs = np.max(probs, axis=1)     
    preds = np.argmax(probs, axis=1)      
    
    
    preds[max_probs < threshold] = 6
    
    return preds



X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

#if we already trained the model beforre then use it ifnot then train and use
if Path(knnModelFile).exists():
    knn = joblib.load(knnModelFile)
    print("Loaded saved KNN model")
else:
    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(X_train, y_train)
    joblib.dump(knn, knnModelFile)
    print("KNN model trained and saved")

# y_pred_knn = knn.predict(X_test)
y_pred_knn = predict_with_rejection(knn,X_test,threshold=0.5)
print("KNN Accuracy:", accuracy_score(y_test, y_pred_knn))
# print(classification_report(y_test, y_pred_knn))


#if we already trained the model beforre then use it ifnot then train and use
if Path(svmModelFile).exists():
    svm = joblib.load(svmModelFile)
    print("Loaded saved SVM model")
else:
    svm = SVC(kernel='rbf', probability=True)
    svm.fit(X_train, y_train)
    joblib.dump(svm, svmModelFile)
    print("SVM model trained and saved")

# y_pred_svm = svm.predict(X_test)
y_pred_svm = predict_with_rejection(svm,X_test,threshold=0.5)
print("SVM Accuracy:", accuracy_score(y_test, y_pred_svm))
# print(classification_report(y_test, y_pred_svm))
