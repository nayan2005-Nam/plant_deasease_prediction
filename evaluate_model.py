import os
import numpy as np
import tensorflow as tf
from PIL import Image

MODEL_PATH = 'model/model_unquant.tflite'
TEST_DIR = 'dataset/dataset/test'
LABELS_PATH = 'model/labels.txt'

def load_labels(path):
    with open(path, 'r') as f:
        return [line.strip() for line in f.readlines()]

def preprocess_image(image_path):
    img = Image.open(image_path).convert('RGB')
    img = img.resize((224, 224))
    img_array = np.array(img, dtype=np.float32)
    # MobileNetV2 expects [-1, 1] range
    img_array = (img_array / 127.5) - 1.0  
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

def evaluate():
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model not found at {MODEL_PATH}")
        return

    # Load TFLite model and allocate tensors.
    interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    labels = load_labels(LABELS_PATH)
    print(f"Loaded {len(labels)} labels.")

    correct_predictions = 0
    total_images = 0
    
    # Walk through test directory
    print(f"Evaluating images in {TEST_DIR}...")
    
    for class_name in os.listdir(TEST_DIR):
        class_dir = os.path.join(TEST_DIR, class_name)
        if not os.path.isdir(class_dir):
            continue
            
        print(f"Processing class: {class_name}")
        
        # Verify if class_name exists in labels
        if class_name not in labels:
            print(f"Warning: Class '{class_name}' found in test set but not in labels file. Skipping.")
            continue
            
        target_label_index = labels.index(class_name)
        
        for image_name in os.listdir(class_dir):
            if not image_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                continue
                
            image_path = os.path.join(class_dir, image_name)
            
            try:
                input_data = preprocess_image(image_path)
                interpreter.set_tensor(input_details[0]['index'], input_data)
                interpreter.invoke()
                output_data = interpreter.get_tensor(output_details[0]['index'])
                
                prediction_idx = np.argmax(output_data[0])
                
                if prediction_idx == target_label_index:
                    correct_predictions += 1
                
                total_images += 1
                
                if total_images % 100 == 0:
                    print(f"Processed {total_images} images. Accuracy so far: {correct_predictions/total_images:.2%}")

            except Exception as e:
                print(f"Error processing {image_path}: {e}")

    if total_images > 0:
        accuracy = correct_predictions / total_images
        print(f"\nFinal Evaluation Results:")
        print(f"Total Images: {total_images}")
        print(f"Correct Predictions: {correct_predictions}")
        print(f"Accuracy: {accuracy:.2%}")
    else:
        print("No images found for evaluation.")

if __name__ == "__main__":
    evaluate()
