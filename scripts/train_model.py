"""Script to train a RandomForest and lightweight CNN for bubble classification."""
import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib
import tensorflow as tf
from tensorflow.keras import layers, models

PATCH_DIR = 'data/training/patches'
LABELS_CSV = 'data/training/labels.csv'
MODEL_DIR = 'models'

# Ensure model directory exists
os.makedirs(MODEL_DIR, exist_ok=True)

def load_data():
    """Load labeled data and extract features."""
    labels_df = pd.read_csv(LABELS_CSV)
    features = []
    labels = []

    for _, row in labels_df.iterrows():
        patch_path = row['patch']
        label = row['label']

        if not os.path.exists(patch_path):
            continue

        image = tf.keras.preprocessing.image.load_img(patch_path, target_size=(32, 32), color_mode='grayscale')
        image_array = tf.keras.preprocessing.image.img_to_array(image)
        features.append(image_array.flatten())
        labels.append(1 if label == 'marked' else 0)

    return np.array(features), np.array(labels)

def save_test_data(X_test, y_test):
    """Save test data to disk for evaluation."""
    test_dir = 'data/test'
    os.makedirs(test_dir, exist_ok=True)

    np.save(os.path.join(test_dir, 'X_test.npy'), X_test)
    np.save(os.path.join(test_dir, 'y_test.npy'), y_test)
    print(f"Test data saved to {test_dir}")

def train_random_forest(features, labels):
    """Train a RandomForest classifier."""
    X_train, X_test, y_train, y_test = train_test_split(features, labels, test_size=0.2, random_state=42)

    # Save test data for evaluation
    save_test_data(X_test, y_test)

    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    print("RandomForest Classification Report:")
    print(classification_report(y_test, y_pred))

    model_path = os.path.join(MODEL_DIR, 'bubble_classifier.pkl')
    joblib.dump(clf, model_path)
    print(f"RandomForest model saved to {model_path}")

def train_cnn(features, labels):
    """Train a lightweight CNN."""
    features = features.reshape(-1, 32, 32, 1) / 255.0  # Normalize pixel values
    X_train, X_test, y_train, y_test = train_test_split(features, labels, test_size=0.2, random_state=42)

    model = models.Sequential([
        layers.Conv2D(16, (3, 3), activation='relu', input_shape=(32, 32, 1)),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(32, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dense(1, activation='sigmoid')
    ])

    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    model.fit(X_train, y_train, epochs=10, batch_size=32, validation_data=(X_test, y_test))

    model_path = os.path.join(MODEL_DIR, 'bubble_cnn.h5')
    model.save(model_path)
    print(f"CNN model saved to {model_path}")

def main():
    features, labels = load_data()
    print(f"Loaded {len(features)} samples.")

    train_random_forest(features, labels)
    train_cnn(features, labels)

if __name__ == '__main__':
    main()