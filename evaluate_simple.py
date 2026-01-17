import os
import numpy as np
import tensorflow as tf
from PIL import Image
import sys

MODEL_PATH = 'model/model_unquant.tflite'
TEST_DIR = 'dataset/dataset/test'
LABELS_PATH = 'model/labels.txt'

print("Starting evaluation script...")
sys.stdout.flush()

def load_labels(path):
    print(f"Loading labels from {path}...")
    with open(path, 'r') as f:
        return [line.strip() for line in f.readlines()]

def preprocess_image(image_path):
    img = Image.open(image_path).convert('RGB')
    img = img.resize((224, 224))
    img_array = np.array(img, dtype=np.float32)
    img_array = (img_array / 127.5) - 1.0  
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

def evaluate():
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model not found at {MODEL_PATH}")
        return

    print("Loading TFLite model...")
    sys.stdout.flush()
    try:
        interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
        interpreter.allocate_tensors()
        print("Model loaded.")
    except Exception as e:
        print(f"Failed to load model: {e}")
        return

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    labels = load_labels(LABELS_PATH)
    print(f"Labels loaded: {len(labels)}")

    count = 0
    # Just try to process a few images to ensure it works
    print("Processing up to 5 images...")
    
    for class_name in os.listdir(TEST_DIR):
        class_dir = os.path.join(TEST_DIR, class_name)
        if not os.path.isdir(class_dir):
            continue
            
        for image_name in os.listdir(class_dir):
            if not image_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                continue
                
            image_path = os.path.join(class_dir, image_name)
            print(f"Testing {image_path}...")
            
            try:
                input_data = preprocess_image(image_path)
                interpreter.set_tensor(input_details[0]['index'], input_data)
                interpreter.invoke()
                output_data = interpreter.get_tensor(output_details[0]['index'])
                
                prediction_idx = np.argmax(output_data[0])
                predicted_label = labels[prediction_idx] if prediction_idx < len(labels) else str(prediction_idx)
                
                print(f"Prediction: {predicted_label} (Confidence: {output_data[0][prediction_idx]:.2f})")
                count += 1
                if count >= 5:
                    print("Finished smoke test of evaluation.")
                    return
            except Exception as e:
                print(f"Error: {e}")

if __name__ == "__main__":
    evaluate()
