# Plant Disease Detector - Hackathon Evaluation Guide

This guide details the project's journey, technical architecture, and future vision for evaluation purposes.

## 1. First Evaluation: Pitch & Problem Statement

### **Problem Statement**
Agriculture is the backbone of many economies, yet potential yields are often lost due to unchecked plant diseases. Farmers, especially in remote areas, lack access to rapid agricultural expertise. Late detection leads to crop wastage, economic loss, and food insecurity.

### **Our Solution: Plant Disease Detector**
We propose a **mobile-first application** powered by **Deep Learning (CNNs)** that allows farmers to:
1.  Take a photo of a diseased plant leaf.
2.  Instantly receive a diagnosis (e.g., "Tomato Early Blight").
3.  Get offline support (using on-device inference).

### **Feasibility**
-   **Dataset**: We are utilizing the open-source **PlantVillage dataset** (50k+ images) covering 14 crop species.
-   **Technology**: 
    -   **Training**: TensorFlow/Keras (MobileNetV2 for efficiency).
    -   **Mobile App**: Flutter (Cross-platform for Android/iOS).
    -   **Inference**: TFLite (Low latency, works offline).

---

## 2. Mid Evaluation: Prototype & Tech Stack

### **Progress Update**
-   **Data Pipeline**: Successfully set up `dataset/` structure and implemented `train.py` using `ImageDataGenerator` for augmentation.
-   **Model Training**: 
    -   Architecture: **MobileNetV2** with Fine-Tuning.
    -   Performance: Optimized with Data Augmentation and Learning Rate Scheduling.
    -   Optimization: Converted model to `.tflite` format for edge deployment.
-   **Adaptive Learning**:
    -   Implemented a **Feedback Loop** where users can correct misclassifications.
    -   Corrected images are automatically added to the training dataset for the next training cycle (Continuous Learning).
-   **Backend/API**: 
    -   Created `app.py` (Flask) to demonstrate model inference capability via a REST API (optional cloud deployment).
-   **Mobile App**: 
    -   Flutter UI implementation in progress.
    -   Camera integration complete.
    -   TFLite plugin integrated.

### **Tech Stack**
-   **Languages**: Python (ML), Dart (App).
-   **Frameworks**: TensorFlow, Flask, Flutter.
-   **Tools**: VS Code, Android Studio.

---

## 3. Final Evaluation: Final Demo & Impact

### **Demonstration Logic**
1.  **User Interface**: Clean, intuitive UI designed for non-technical users.
2.  **Workflow**:
    -   User opens app -> Selects Camera/Gallery.
    -   Image is passed to the TFLite interpreter.
    -   App displays the Disease Name and Confidence Score.
3.  **Accuracy**: The model correctly identifies 15 classes of diseases (e.g., Tomato, Potato, Pepper).

### **Code Quality**
-   **Modular Structure**:
    -   `train.py`: Advanced training pipeline with fine-tuning and callbacks.
    -   `app.py`: Full-stack web application with User Authentication and Feedback System.
    -   `model/`: Organized model artifacts (`.tflite`, `labels.txt`).
    -   `datasets/`: Clean data ingestion pipeline.
-   **Reproducibility**: `requirements.txt` ensures environment consistency.

### **Future Scope**
-   **Remedies**: Integrate a database of cures/pesticides for each detected disease.
-   **Geo-tagging**: Map disease outbreaks to alert nearby farmers.
-   **Regional Languages**: Localize the app for rural farmers.
-   **Community**: Add a "Ask an Expert" feature for ambiguous cases.

### **Conclusion**
The Plant Disease Detector bridges the gap between sophisticated AI and the field, empowering farmers to save their crops through timely, accurate detection.
