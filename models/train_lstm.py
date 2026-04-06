import sys
import os
import tensorflow as tf

# Add the project root to Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Now import your modules
from data.prepare_sequences import prepare_sequences
from models.lstm_model import build_lstm
from sklearn.model_selection import train_test_split
import numpy as np

def main():
    print("=" * 50)
    print("TRAINING LSTM MODEL FOR CEREBRAL PALSY PREDICTION")
    print("=" * 50)
    
    # Prepare data
    csv_path = os.path.join("data", "infant_pose_dataset.csv")
    X, y = prepare_sequences(csv_path)
    
    if X is None or y is None:
        print("Failed to prepare data. Exiting...")
        return
    
    print(f"\nTraining data shape: {X.shape}")
    print(f"Labels shape: {y.shape}")
    
    # Split data
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Train set: {X_train.shape[0]} samples")
    print(f"Validation set: {X_val.shape[0]} samples")
    
    # Build model
    num_features = X.shape[2]
    num_classes = len(np.unique(y))
    
    print(f"\nNumber of features: {num_features}")
    print(f"Number of classes: {num_classes}")
    
    model = build_lstm(num_features, num_classes)
    
    # Model summary
    print("\nModel Architecture:")
    model.summary()
    
    # Callbacks
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath='models/cp_lstm_best.h5',
            monitor='val_accuracy',
            save_best_only=True,
            mode='max'
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-6
        )
    ]
    
    # Train model
    print("\nStarting training...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=100,
        batch_size=32,
        callbacks=callbacks,
        verbose=1
    )
    
    # Save final model
    model.save("models/cp_lstm.h5")
    
    # Evaluate
    print("\nTraining completed!")
    print(f"Model saved to models/cp_lstm.h5")
    
    # Final evaluation
    train_loss, train_acc, train_prec, train_rec = model.evaluate(X_train, y_train, verbose=0)
    val_loss, val_acc, val_prec, val_rec = model.evaluate(X_val, y_val, verbose=0)
    
    print("\nFinal Results:")
    print(f"Training - Accuracy: {train_acc:.4f}, Precision: {train_prec:.4f}, Recall: {train_rec:.4f}")
    print(f"Validation - Accuracy: {val_acc:.4f}, Precision: {val_prec:.4f}, Recall: {val_rec:.4f}")

if __name__ == "__main__":
    # Ensure tensorflow doesn't use all GPU memory
    physical_devices = tf.config.list_physical_devices('GPU')
    if physical_devices:
        tf.config.experimental.set_memory_growth(physical_devices[0], True)
    
    main()