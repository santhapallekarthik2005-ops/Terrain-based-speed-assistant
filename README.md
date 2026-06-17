# Terrain-Based Speed Assistant

An AI-powered driver assistance system that analyzes road terrain in real time and recommends safe vehicle speeds based on surface conditions.

## Overview

Driving on unfamiliar roads can be dangerous when terrain conditions change unexpectedly. Potholes, damaged roads, and rough surfaces can reduce vehicle stability and increase accident risk if drivers maintain inappropriate speeds.

This project uses Computer Vision and Deep Learning to classify road terrain and provide speed recommendations before the vehicle reaches hazardous sections of the road.

The system is designed to run on edge devices such as a Raspberry Pi, enabling offline operation without requiring cloud connectivity.

---

## Features

* Real-time terrain classification
* Pothole and smooth-road detection
* Dynamic speed recommendation
* Confidence-based predictions
* Raspberry Pi deployment support
* TensorFlow Lite compatibility
* Offline edge AI inference
* Live camera feed processing

---

## System Workflow

1. Capture road images using a camera.
2. Preprocess images for model inference.
3. Classify terrain using a trained CNN model.
4. Determine terrain category.
5. Recommend a safe driving speed.
6. Display prediction confidence and speed suggestion.

---

## Technologies Used

### Software

* Python
* TensorFlow / Keras
* OpenCV
* NumPy
* Scikit-Learn

### Hardware

* Raspberry Pi
* USB Camera / Pi Camera

### Machine Learning

* MobileNetV2 Transfer Learning
* Image Classification
* TensorFlow Lite Optimization

---

## Model Performance

| Metric          | Score     |
| --------------- | --------- |
| Accuracy        | 99%       |
| Precision       | 0.99      |
| Recall          | 0.99      |
| F1-Score        | 0.99      |
| Inference Speed | 13.68 FPS |

Dataset Size: **708 Images**

Classes:

* Pothole
* Smooth Road

---

## Project Structure

```text
terrain-speed-assistant/
│
├── dataset/
├── models/
├── src/
│   ├── train_model.py
│   ├── evaluate.py
│   └── demo.py
│
├── results/
├── docs/
├── requirements.txt
└── README.md
```

---

## Installation

Clone the repository:

```bash
git clone https://github.com/yourusername/terrain-speed-assistant.git
cd terrain-speed-assistant
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate the environment:

Windows:

```bash
venv\Scripts\activate
```

Linux:

```bash
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Running the Project

Train the model:

```bash
python train_model.py
```

Evaluate performance:

```bash
python evaluate.py
```

Run real-time detection:

```bash
python demo.py
```

---

## Challenges Faced

* Dataset collection and organization
* Image quality inconsistencies
* Model overfitting prevention
* TensorFlow Lite conversion issues
* Raspberry Pi optimization
* Real-time inference performance tuning
* Lighting and environmental variations

---

## Future Improvements

* Additional terrain classes
* GPS-based speed adaptation
* Weather-aware recommendations
* Object detection integration
* Autonomous vehicle compatibility
* Mobile application dashboard

---

## Results

The trained model successfully classifies road terrain with 99% accuracy while maintaining real-time performance. The system demonstrates how Edge AI can be applied to driver assistance and intelligent transportation applications.

---

## Author

Karthik

Embedded Systems | Machine Learning | Computer Vision | Edge AI | Raspberry Pi
