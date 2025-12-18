import cv2
import numpy as np
import joblib
from tmpextraction import extract_features

# Load model and scaler
print("Loading model and scaler...")
model = joblib.load("knn_model.pkl")
scaler = joblib.load("scaler.pkl")
print("Model and scaler loaded successfully!")

cap = cv2.VideoCapture(0)
labels = ["Glass", "Paper", "Cardboard", "Plastic", "Metal", "Trash", "Unknown"]

# TUNABLE PARAMETERS - Adjust these to improve "Unknown" detection
CONFIDENCE_THRESHOLD = 0.70  # If max confidence < 70%, classify as Unknown
MIN_DISTANCE_THRESHOLD = 50.0  # If avg distance to neighbors > 50, classify as Unknown

# Check if camera opened
if not cap.isOpened():
    print("Error: Could not open camera. Try changing VideoCapture(0) to VideoCapture(1)")
    exit()

print("\nReal-time Material Classifier Started!")
print(f"Confidence Threshold: {CONFIDENCE_THRESHOLD:.0%}")
print(f"Distance Threshold: {MIN_DISTANCE_THRESHOLD:.1f}")
print("Press 'q' to quit, 'u' to see Unknown threshold info")
print("-" * 60)

frame_count = 0
prediction_interval = 3  # Predict every 3 frames
show_debug = False

while True:
    ret, frame = cap.read()
    if not ret:
        break

    if frame_count % prediction_interval == 0:
        try:
            # Extract and scale features
            features = extract_features(frame).reshape(1, -1)
            features_scaled = scaler.transform(features)
            
            # Get prediction probabilities
            probs = model.predict_proba(features_scaled)[0]
            pred = np.argmax(probs)
            confidence = probs[pred]
            
            # Get distances to nearest neighbors (for KNN only)
            distances, indices = model.kneighbors(features_scaled)
            avg_distance = np.mean(distances[0])
            
            # REJECTION LOGIC: Two conditions for "Unknown"
            is_unknown = False
            rejection_reason = ""
            
            # Condition 1: Low confidence
            if confidence < CONFIDENCE_THRESHOLD:
                is_unknown = True
                rejection_reason = f"Low confidence ({confidence:.1%})"
            
            # Condition 2: Far from all training examples
            if avg_distance > MIN_DISTANCE_THRESHOLD:
                is_unknown = True
                rejection_reason = f"High distance ({avg_distance:.1f})"
            
            # Apply rejection
            if is_unknown:
                pred = 6  # Unknown
                class_name = "Unknown"
                color = (0, 0, 255)  # Red
            else:
                class_name = labels[pred]
                
                # Color coding based on class
                if class_name == "Trash":
                    color = (0, 165, 255)  # Orange
                elif class_name in ["Paper", "Cardboard"]:
                    color = (0, 255, 255)  # Yellow
                else:
                    color = (0, 255, 0)  # Green
            
            # Prepare display text
            main_text = f"{class_name}"
            conf_text = f"Conf: {confidence:.1%} | Dist: {avg_distance:.1f}"
            
            if is_unknown:
                detail_text = rejection_reason
            else:
                # Show top 2 predictions
                top2_indices = np.argsort(probs)[-2:][::-1]
                second_best = labels[top2_indices[1]]
                second_conf = probs[top2_indices[1]]
                detail_text = f"2nd: {second_best} ({second_conf:.1%})"
                
        except Exception as e:
            class_name = "Error"
            conf_text = str(e)
            detail_text = ""
            color = (255, 0, 255)
            print(f"Error: {e}")
    
    frame_count += 1
    
    # Display information on frame
    cv2.putText(frame, main_text, (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 3)
    cv2.putText(frame, conf_text, (20, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(frame, detail_text, (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)
    
    # Optional: Show threshold lines
    if show_debug:
        cv2.putText(frame, f"Threshold: {CONFIDENCE_THRESHOLD:.0%}", (20, 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 100, 100), 1)
    
    cv2.imshow("Material Classifier - Real Time", frame)
    
    # Handle key presses
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('u'):
        show_debug = not show_debug
        print(f"Debug mode: {'ON' if show_debug else 'OFF'}")
    elif key == ord('+'):
        CONFIDENCE_THRESHOLD = min(0.95, CONFIDENCE_THRESHOLD + 0.05)
        print(f"Confidence threshold increased to {CONFIDENCE_THRESHOLD:.0%}")
    elif key == ord('-'):
        CONFIDENCE_THRESHOLD = max(0.50, CONFIDENCE_THRESHOLD - 0.05)
        print(f"Confidence threshold decreased to {CONFIDENCE_THRESHOLD:.0%}")

cap.release()
cv2.destroyAllWindows()
print("\nCamera closed. Goodbye!")