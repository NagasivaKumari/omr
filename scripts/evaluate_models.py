import os
import joblib
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import tensorflow as tf
import json

# Paths
random_forest_model_path = "f:/Evaluation/models/bubble_classifier.pkl"
cnn_model_path = "f:/Evaluation/models/bubble_cnn.h5"
data_dir = "data/test/"  # Update with the actual test data directory

# Load RandomForest model
rf_model = joblib.load(random_forest_model_path)

# Load CNN model
cnn_model = load_model(cnn_model_path)

# Data generator for CNN
cnn_datagen = ImageDataGenerator(rescale=1./255)
cnn_generator = cnn_datagen.flow_from_directory(
    data_dir,
    target_size=(64, 64),
    batch_size=32,
    class_mode='categorical',  # Use categorical for multi-class
    shuffle=False,
    color_mode='grayscale'
)

# Debugging: Print image properties
print("Debugging: Checking image properties in data directory...")
for root, dirs, files in os.walk(data_dir):
    for file in files:
        if file.endswith(".png"):
            image_path = os.path.join(root, file)
            image = tf.keras.preprocessing.image.load_img(image_path, color_mode='grayscale')
            print(f"Image: {file}, Size: {image.size}, Mode: {image.mode}")
            break  # Check only the first image

# Debugging: Check the shape of data from cnn_generator
for batch_images, batch_labels in cnn_generator:
    print(f"Batch images shape: {batch_images.shape}")
    print(f"Batch labels shape: {batch_labels.shape}")
    break  # Check only the first batch

# Organize test data into subdirectories for CNN evaluation
def organize_test_data():
    X_test = np.load(os.path.join(data_dir, "X_test.npy"))
    y_test = np.load(os.path.join(data_dir, "y_test.npy"))

    class_dirs = [os.path.join(data_dir, f"class_{i}") for i in range(2)]
    for class_dir in class_dirs:
        os.makedirs(class_dir, exist_ok=True)

    for i, (image, label) in enumerate(zip(X_test, y_test)):
        class_dir = class_dirs[int(label)]

        # Debugging: Print image shape before processing
        print(f"Processing image {i}: Original shape {image.shape}")

        # Ensure image is a NumPy array and expand to 3D if necessary
        image = np.array(image)
        if len(image.shape) == 2:  # If 2D, expand to 3D
            image = np.expand_dims(image, axis=-1)

        # Debugging: Print image shape after expanding
        print(f"Processing image {i}: Expanded shape {image.shape}")

        # Resize to (32, 36, 1) for CNN input
        try:
            image_resized = tf.image.resize(image, (32, 36)).numpy()
            image_resized = image_resized.reshape(32, 36, 1)  # Ensure correct shape
        except Exception as e:
            print(f"Error resizing image {i}: {e}")
            continue

        image_path = os.path.join(class_dir, f"test_image_{i}.png")
        tf.keras.preprocessing.image.save_img(image_path, image_resized)

    print("Test data organized for CNN evaluation.")

# Save evaluation results to JSON
def save_evaluation_results(report, confusion_matrix, model_name):
    results_dir = "results"
    os.makedirs(results_dir, exist_ok=True)
    results_path = os.path.join(results_dir, f"{model_name}_evaluation.json")

    with open(results_path, "w") as f:
        json.dump({
            "classification_report": report,
            "confusion_matrix": confusion_matrix.tolist()
        }, f, indent=4)

    print(f"Evaluation results saved to {results_path}")

# Evaluate RandomForest model
def evaluate_random_forest():
    X_test = np.load(os.path.join(data_dir, "X_test.npy"))
    y_test = np.load(os.path.join(data_dir, "y_test.npy"))

    y_pred = rf_model.predict(X_test)
    report = classification_report(y_test, y_pred, output_dict=True)
    cm = confusion_matrix(y_test, y_pred)

    print("RandomForest Classification Report:")
    print(report)
    print("Confusion Matrix:")
    print(cm)

    save_evaluation_results(report, cm, "random_forest")

# Evaluate CNN model
def evaluate_cnn():
    y_pred = cnn_model.predict(cnn_generator)
    y_pred_classes = np.argmax(y_pred, axis=1)
    y_true = cnn_generator.classes

    report = classification_report(y_true, y_pred_classes, output_dict=True)
    cm = confusion_matrix(y_true, y_pred_classes)

    print("CNN Classification Report:")
    print(report)
    print("Confusion Matrix:")
    print(cm)

    save_evaluation_results(report, cm, "cnn")

if __name__ == "__main__":
    print("Organizing Test Data...")
    organize_test_data()

    print("\nEvaluating RandomForest Model...")
    evaluate_random_forest()

    print("\nEvaluating CNN Model...")
    evaluate_cnn()