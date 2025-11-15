# Project 8: Gender Detection Using CNNs and OpenCV

This project implements a **real-time gender detection system** using deep learning. A convolutional neural network (CNN) is trained to detect faces from a live webcam feed and predict gender as either "man" or "woman." The system is built using **TensorFlow/Keras** for deep learning and **OpenCV** for real-time video processing.

---

## Visuals & Demo

* **Project Demo Video:** [Watch Demo](assets/demo.mp4)  
* **Project Image:** ![Training Metrics](assets/image.png)  

---

## Features
- **Real-time Face Detection**: Detects faces from live webcam feed using OpenCV.
- **Gender Classification**: CNN-based gender prediction for "man" or "woman".
- **Data Augmentation**: Enhances training data with transformations to improve generalization.
- **Training Visualization**: Plots of training/validation accuracy and loss over epochs.

---

## Dataset
The model is trained on a custom face dataset organized into two categories:
- **Man:** Images of male faces.
- **Woman:** Images of female faces.

Preprocessing includes resizing images to 96x96 pixels and normalizing pixel values to [0,1].

---

## Folder Structure

```

Project-08-Gender-Detection-Webcam/
├── README.md
├── requirements.txt             # Python dependencies
├── gender_dataset_face/         # Raw dataset of face images
├── train.py                     # Script to train CNN model
├── detect_gender_webcam.py      # Script for real-time webcam detection
├── models/
│   └── final_model.h5           # Saved trained CNN model
├── assets/
│   ├── demo.mp4                 # Video demonstration
│   ├── training_metrics.png     # Training and validation metrics plot
│   └── documentation.pdf        # Project documentation
└── src/
├── preprocessing.py         # Data preprocessing scripts
└── model_architecture.py    # CNN architecture definition

````

---

## How to Run

1. **Install Dependencies:**
```bash
pip install -r requirements.txt
````

2. **Train the Model (Optional):**

```bash
python train.py
```

3. **Run Real-Time Gender Detection:**

```bash
python detect_gender_webcam.py
```

* Press `Q` to quit the application.

---

## Architecture

* **Convolutional Layers** for automatic feature extraction.
* **Batch Normalization & Dropout** to prevent overfitting.
* **Max Pooling Layers** to reduce spatial dimensions.
* **Fully Connected Layers** with sigmoid activation for final classification.

---

## Technologies Used

* **TensorFlow / Keras**: Deep learning framework.
* **OpenCV**: Real-time face detection and webcam processing.
* **NumPy**: Array and matrix operations.
* **Matplotlib**: Visualization of training metrics.

---

## Key Insights

* The CNN model achieves stable training accuracy after several epochs.
* Data augmentation significantly improved generalization.
* The model performs well on unseen faces, demonstrating practical real-time application.

---

## Summary

This project provides a complete pipeline for **real-time gender detection**:

* Data preprocessing & augmentation
* CNN model training
* Real-time webcam integration
* Visualization of training performance
* Model saving for deployment

It is suitable for research, educational purposes, or as a starting point for similar computer vision projects.

---

## Author

**Emmanuel Odedele**
Machine Learning | AI | Data Science
