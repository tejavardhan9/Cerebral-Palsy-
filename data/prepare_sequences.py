import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import os

def prepare_sequences(csv_path):
    """Prepare data for LSTM training"""
    try:
        # Read CSV
        df = pd.read_csv(csv_path)
        print(f"Dataset shape: {df.shape}")
        print(f"Columns: {df.columns.tolist()}")
        
        # Check if required column exists
        if 'cp_label' not in df.columns:
            print("Error: 'cp_label' column not found in CSV")
            print(f"Available columns: {df.columns.tolist()}")
            return None, None
        
        # Define feature columns (exclude label and ID columns)
        exclude_cols = ['frame_id', 'cp_label']
        feature_cols = [col for col in df.columns if col not in exclude_cols]
        
        print(f"Using features: {feature_cols}")
        print(f"Number of features: {len(feature_cols)}")
        
        # Extract features
        X = df[feature_cols].values.astype("float32")
        
        # Encode labels
        le = LabelEncoder()
        y = le.fit_transform(df['cp_label'])
        
        print(f"Features shape: {X.shape}")
        print(f"Labels shape: {y.shape}")
        print(f"Label distribution: {pd.Series(y).value_counts().to_dict()}")
        print(f"Label mapping: {dict(zip(le.classes_, le.transform(le.classes_)))}")
        
        # Create models directory if it doesn't exist
        os.makedirs("models", exist_ok=True)
        
        # Save label mapping
        np.save("models/label_classes.npy", le.classes_)
        print(f"Saved label classes to models/label_classes.npy")
        
        # Reshape for LSTM: (samples, timesteps, features)
        X = X.reshape(X.shape[0], 1, X.shape[1])
        
        return X, y
        
    except Exception as e:
        print(f"Error in prepare_sequences: {e}")
        return None, None