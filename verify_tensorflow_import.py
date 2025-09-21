# Standalone script to verify TensorFlow import
try:
    from tensorflow.keras.models import load_model
    print("TensorFlow import successful.")
except ImportError as e:
    print(f"TensorFlow import failed: {e}")