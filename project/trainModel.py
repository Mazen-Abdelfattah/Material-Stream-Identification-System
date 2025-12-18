import cv2
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
import joblib

# from extractFeatures import extract_features
from tmpextraction import extract_features

USE_AUGMENTED = True

datasetPath = Path("dataset")
augmentedDatasetPath = Path("augmented_dataset")
featuresFile = "features_dataset.pkl"
knnModelFile = "knn_model.pkl"            
svmModelFile = "svm_model.pkl"          
scalerFile = "scaler.pkl"   

typesLabelsDict = {
    'glass': 0,
    'paper': 1,
    'cardboard': 2,
    'plastic': 3,
    'metal': 4,
    'trash': 5,
    'unknown': 6,
}

def loadImages(path):
    X = []
    y = []
    for typeName, label in typesLabelsDict.items():
        if typeName == 'unknown':
            continue
            
        imgPaths = list(path.glob(f"{typeName}/*.jpg"))
        for imgPath in imgPaths:
            img = cv2.imread(str(imgPath))
            if img is not None:
                features = extract_features(img)
                X.append(features)
                y.append(label)
    return np.array(X), np.array(y)


def predict_with_rejection(model, X, threshold=0.70):
    """
    Predict with rejection mechanism for 'Unknown' class
    Returns: predictions only (not confidence scores)
    """
    probs = model.predict_proba(X)        
    max_probs = np.max(probs, axis=1)     
    preds = np.argmax(probs, axis=1)      
    
    # If confidence is below threshold, classify as Unknown (6)
    preds[max_probs < threshold] = 6
    
    return preds


# Load or extract features
if Path(featuresFile).exists():
    print("Loading saved features...")
    X, y = joblib.load(featuresFile)
else:
    print("Extracting features from dataset...")
    X, y = loadImages(datasetPath)
    
    if USE_AUGMENTED:
        X_aug, y_aug = loadImages(augmentedDatasetPath)
        X = np.vstack([X, X_aug])
        y = np.hstack([y, y_aug])
    
    joblib.dump((X, y), featuresFile)
    print(f"Features saved to {featuresFile}")

print(f"\nTotal samples: {len(y)}")
print("\nClass Distribution:")
print("-" * 40)
class_names = ['Glass', 'Paper', 'Cardboard', 'Plastic', 'Metal', 'Trash']
for label, name in enumerate(class_names):
    count = np.sum(y == label)
    percentage = (count / len(y)) * 100
    print(f"{name:12} : {count:5} images ({percentage:5.1f}%)")
print("-" * 40)

# Calculate class weights to handle imbalance
class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(y),
    y=y
)
class_weight_dict = {i: class_weights[i] for i in range(len(class_weights))}

print("\nClass Weights (to balance training):")
print("-" * 40)
for label, name in enumerate(class_names):
    print(f"{name:12} : {class_weight_dict[label]:.3f}")
print("-" * 40)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Standardize features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
joblib.dump(scaler, scalerFile)
print(f"\nScaler saved to {scalerFile}")


# Train KNN
print("\n" + "="*60)
print("TRAINING K-NEAREST NEIGHBORS CLASSIFIER")
print("="*60)

if Path(knnModelFile).exists():
    knn = joblib.load(knnModelFile)
    print("Loaded saved KNN model")
else:
    print("Training new KNN model...")
    knn = KNeighborsClassifier(
        n_neighbors=7,
        weights='distance',
        metric='euclidean'
    )
    knn.fit(X_train, y_train)
    joblib.dump(knn, knnModelFile)
    print("KNN model trained and saved")

# Test with different thresholds
print("\nKNN Results with different confidence thresholds:")
print("-" * 60)
for threshold in [0.50, 0.60, 0.70, 0.80]:
    y_pred_knn = predict_with_rejection(knn, X_test, threshold=threshold)
    accuracy = accuracy_score(y_test, y_pred_knn)
    n_unknown = np.sum(y_pred_knn == 6)
    unknown_pct = (n_unknown / len(y_pred_knn)) * 100
    print(f"Threshold {threshold:.2f}: Accuracy={accuracy:.4f}, "
          f"Unknown predictions={n_unknown} ({unknown_pct:.1f}%)")

# Use threshold 0.70 for final evaluation
y_pred_knn = predict_with_rejection(knn, X_test, threshold=0.70)
knn_accuracy = accuracy_score(y_test, y_pred_knn)
print(f"\nFinal KNN Accuracy (threshold=0.70): {knn_accuracy:.4f} ({knn_accuracy*100:.2f}%)")


# Train SVM with class weights
print("\n" + "="*60)
print("TRAINING SUPPORT VECTOR MACHINE CLASSIFIER")
print("="*60)

if Path(svmModelFile).exists():
    svm = joblib.load(svmModelFile)
    print("Loaded saved SVM model")
else:
    print("Training new SVM model with class weights...")
    svm = SVC(
        kernel='rbf',
        probability=True,
        class_weight=class_weight_dict,
        C=1.0,
        gamma='scale'
    )
    svm.fit(X_train, y_train)
    joblib.dump(svm, svmModelFile)
    print("SVM model trained and saved")

# Test with different thresholds
print("\nSVM Results with different confidence thresholds:")
print("-" * 60)
for threshold in [0.50, 0.60, 0.70, 0.80]:
    y_pred_svm = predict_with_rejection(svm, X_test, threshold=threshold)
    accuracy = accuracy_score(y_test, y_pred_svm)
    n_unknown = np.sum(y_pred_svm == 6)
    unknown_pct = (n_unknown / len(y_pred_svm)) * 100
    print(f"Threshold {threshold:.2f}: Accuracy={accuracy:.4f}, "
          f"Unknown predictions={n_unknown} ({unknown_pct:.1f}%)")

# Use threshold 0.70 for final evaluation
y_pred_svm = predict_with_rejection(svm, X_test, threshold=0.70)
svm_accuracy = accuracy_score(y_test, y_pred_svm)
print(f"\nFinal SVM Accuracy (threshold=0.70): {svm_accuracy:.4f} ({svm_accuracy*100:.2f}%)")


# Detailed Reports
print("\n" + "="*60)
print("DETAILED CLASSIFICATION REPORT (SVM, Threshold=0.70)")
print("="*60)
class_names_with_unknown = class_names + ['Unknown']
print(classification_report(
    y_test, 
    y_pred_svm, 
    target_names=class_names_with_unknown,
    labels=list(range(7)),
    zero_division=0
))

# Confusion Matrix
print("\nConfusion Matrix (SVM):")
print("-" * 60)
cm = confusion_matrix(y_test, y_pred_svm, labels=list(range(6)))
print("            Glass Paper Card  Plast Metal Trash")
for i, name in enumerate(class_names):
    print(f"{name:8} : {cm[i]}")

# Per-class accuracy
print("\nPer-Class Accuracy (SVM):")
print("-" * 60)
for i, name in enumerate(class_names):
    mask = y_test == i
    if np.sum(mask) > 0:
        class_acc = accuracy_score(y_test[mask], y_pred_svm[mask])
        print(f"{name:12} : {class_acc:.4f} ({class_acc*100:.1f}%)")

print("\n" + "="*60)
print("TRAINING COMPLETE!")
print("="*60)
print(f"Best Model: SVM with confidence threshold 0.70")
print(f"Final Accuracy: {svm_accuracy:.4f} ({svm_accuracy*100:.2f}%)")
print(f"Models saved: {knnModelFile}, {svmModelFile}")
print(f"Scaler saved: {scalerFile}")