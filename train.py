
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, Input
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
import os

# Configuration
DATASET_DIR = 'dataset/dataset/train' # Ensure this matches where setup_dataset.py puts things
IMG_SIZE = (224, 224)
BATCH_SIZE = 32 # Increased from 4
INITIAL_EPOCHS = 10 # Phase 1: Train head
FINE_TUNE_EPOCHS = 10 # Phase 2: Fine tune
LEARNING_RATE = 0.001

def build_model(num_classes):
    # MobileNetV2 expects inputs in [-1, 1]
    input_tensor = Input(shape=IMG_SIZE + (3,))
    
    # Pre-trained base
    base_model = MobileNetV2(weights='imagenet', include_top=False, input_tensor=input_tensor)
    
    # Freeze the base model
    base_model.trainable = False
    
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.5)(x) # Dropout for regularization
    predictions = Dense(num_classes, activation='softmax')(x)
    
    model = Model(inputs=base_model.input, outputs=predictions)
    return model, base_model

def train():
    if not os.path.exists(DATASET_DIR):
        print(f"Error: Dataset directory '{DATASET_DIR}' not found.")
        print("Please run 'setup_dataset.py' first.")
        return

    # Data Generators
    # MobileNetV2 preprocess input: pixels in range [-1, 1]
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

    train_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest',
        validation_split=0.2
    )

    print("Loading Training Data...")
    train_generator = train_datagen.flow_from_directory(
        DATASET_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='training'
    )

    print("Loading Validation Data...")
    validation_generator = train_datagen.flow_from_directory(
        DATASET_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='validation'
    )

    if train_generator.samples == 0:
        print("No images found! Check your dataset structure.")
        return

    # Save Class Indices (Labels)
    labels = {v: k for k, v in train_generator.class_indices.items()}
    if not os.path.exists('model'):
        os.makedirs('model')
    
    with open('model/labels.txt', 'w') as f:
        for i in range(len(labels)):
            f.write(labels[i] + '\n')
    print(f"Labels saved to model/labels.txt ({len(labels)} classes)")

    # Build Model
    num_classes = train_generator.num_classes
    model, base_model = build_model(num_classes)
    
    # Callbacks
    checkpoint = ModelCheckpoint(
        'model/best_model.keras', 
        monitor='val_accuracy', 
        save_best_only=True, 
        mode='max', 
        verbose=1
    )
    early_stopping = EarlyStopping(
        monitor='val_loss', 
        patience=5, 
        restore_best_weights=True
    )
    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss', 
        factor=0.2, 
        patience=3, 
        min_lr=1e-6
    )

    # --- Phase 1: Train Top Layer ---
    print("\n--- Phase 1: Training Top Layer ---")
    model.compile(optimizer=Adam(learning_rate=LEARNING_RATE),
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])

    history1 = model.fit(
        train_generator,
        steps_per_epoch=train_generator.samples // BATCH_SIZE,
        validation_data=validation_generator,
        validation_steps=validation_generator.samples // BATCH_SIZE,
        epochs=INITIAL_EPOCHS,
        callbacks=[checkpoint, early_stopping]
    )

    # --- Phase 2: Fine Tuning ---
    print("\n--- Phase 2: Fine Tuning ---")
    # Unfreeze the base model
    base_model.trainable = True
    
    # Fine-tune starting from layer 100 roughly (MobileNetV2 has 154 layers)
    # This keeps the lower-level features fixed and only refines high-level ones
    fine_tune_at = 100
    for layer in base_model.layers[:fine_tune_at]:
        layer.trainable = False
        
    # Recompile with a low learning rate
    model.compile(optimizer=Adam(learning_rate=LEARNING_RATE / 10),
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])

    history2 = model.fit(
        train_generator,
        steps_per_epoch=train_generator.samples // BATCH_SIZE,
        validation_data=validation_generator,
        validation_steps=validation_generator.samples // BATCH_SIZE,
        epochs=FINE_TUNE_EPOCHS,
        callbacks=[checkpoint, early_stopping, reduce_lr]
    )

    # Save Final Model
    model.save('model/plant_disease_model.h5')
    print("Model saved to model/plant_disease_model.h5")

    # Convert to TFLite
    print("Converting to TFLite...")
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_model = converter.convert()
    with open('model/model_unquant.tflite', 'wb') as f:
        f.write(tflite_model)
    print("TFLite model saved to model/model_unquant.tflite")

if __name__ == '__main__':
    train()
