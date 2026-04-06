import sys
import os

# Add the project root to Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.prepare_sequences import prepare_sequences
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
import tensorflow as tf
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

def main():
    print("EVALUATING LSTM MODEL")
    print("=" * 50)
    
    # Load data
    csv_path = os.path.join("data", "infant_pose_dataset.csv")
    X, y = prepare_sequences(csv_path)
    
    if X is None or y is None:
        print("Failed to load data")
        return
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Load model
    try:
        model = tf.keras.models.load_model("models/cp_lstm.h5")
        print("✓ Model loaded successfully")
    except:
        print("✗ Failed to load model. Training new model...")
        from models.lstm_model import build_lstm
        model = build_lstm(X.shape[2], len(np.unique(y)))
        model.fit(X_train, y_train, epochs=30, batch_size=16, verbose=0)
        model.save("models/cp_lstm.h5")
    
    # Make predictions
    y_pred_proba = model.predict(X_test)
    y_pred = np.argmax(y_pred_proba, axis=1)
    
    # Load label mapping
    try:
        label_classes = np.load("models/label_classes.npy", allow_pickle=True)
    except:
        label_classes = ['Normal', 'CP_Risk']
    
    # Calculate metrics
    print("\n" + "=" * 50)
    print("MODEL PERFORMANCE METRICS")
    print("=" * 50)
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted')
    recall = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')
    
    print(f"\nOverall Metrics:")
    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1 Score : {f1:.4f}")
    
    # Detailed classification report
    print(f"\nDetailed Classification Report:")
    print(classification_report(y_test, y_pred, target_names=label_classes))
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    
    # Plot confusion matrix
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=label_classes, 
                yticklabels=label_classes)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig('models/confusion_matrix.png', dpi=100)
    print(f"\n✓ Confusion matrix saved to models/confusion_matrix.png")
    
    # Per-class accuracy
    print(f"\nPer-class Accuracy:")
    for i, class_name in enumerate(label_classes):
        class_indices = np.where(y_test == i)[0]
        if len(class_indices) > 0:
            class_acc = np.mean(y_pred[class_indices] == y_test[class_indices])
            print(f"  {class_name}: {class_acc:.4f} ({len(class_indices)} samples)")

if __name__ == "__main__":
    main()