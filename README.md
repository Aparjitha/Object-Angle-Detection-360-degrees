# 🔍 AI-Powered 360° Angle Detection System using YOLOv8

This project presents a deep learning-based system for detecting object orientation at discrete angles across a full 360° spectrum. Using the Ultralytics YOLOv8 object detection framework, we trained a model to classify objects based on their angle of rotation, making it suitable for applications in robotics, autonomous systems, augmented reality, and smart surveillance.

---

## 📌 Project Highlights

- **Model Architecture**: Utilized YOLOv8n (Nano variant) for faster inference on edge devices with the option to switch to YOLOv8m for improved accuracy.
- **Custom Dataset**: Trained on a curated dataset consisting of 8 labeled angular directions — 0°, 45°, 90°, 135°, 180°, 225°, 270°, and 315°.
- **Training Pipeline**: Fine-tuned with data augmentation, learning rate scheduling, and early stopping to enhance generalization.
- **Validation & Evaluation**:
  - Evaluated with confusion matrix and class-wise accuracy reporting.
  - Calculated overall model accuracy.
  - Visualized predictions on test images to inspect bounding boxes and angle classification.
  - Generated ROC curves for multi-class evaluation using one-vs-rest strategy.

---

## 📊 Results

- **Accuracy**: Reported both overall and class-wise accuracy metrics.
- **Visualization**: Inference visualizations were created to demonstrate model performance on unseen test data.
- **Confusion Matrix**: Provided insights into model performance per angle class.
- **ROC Curve**: Plotted ROC curves for each class to analyze classification effectiveness.

---

## 🛠 Tools & Libraries

- **YOLOv8** (Ultralytics)
- **PyTorch**
- **OpenCV & PIL** for image processing
- **Scikit-learn** for metrics and evaluation
- **Google Colab** for training and testing with GPU/CPU support

---

## 🧠 Potential Applications

- Pose estimation and direction classification in robotics
- Object orientation detection in AR/VR environments
- Direction-aware video analytics and surveillance
- Intelligent drone or vehicle navigation systems

---

## 🚀 Future Enhancements

- Integrate real-time webcam-based detection.
- Expand dataset to include more rotation angles or 3D orientations.
- Deploy the model on embedded devices (Jetson Nano, Raspberry Pi).
- Combine with tracking algorithms for angle-aware object tracking.

---
