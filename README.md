# AI-Based Marine Ecosystem Monitoring System

## Author
Fesmi P

## Description
This project focuses on analyzing marine environments using computer vision techniques. It detects fish and classifies coral reefs as healthy or bleached using deep learning models.

## Features
- Fish detection using YOLOv8
- Coral reef classification (Healthy vs Bleached)
- Image-based analysis of marine ecosystem
- Performance evaluation on test data
- Visualization of results

## Tech Stack
- Python
- YOLOv8 (Ultralytics)
- TensorFlow / Keras
- OpenCV
- NumPy

## Dataset
- Marine fish dataset (Roboflow / custom)
- Coral reef dataset (healthy vs bleached images)

## How to Run
1. Install dependencies:
   pip install ultralytics tensorflow opencv-python numpy

2. Train model:
   python train.py

3. Run detection/classification:
   python predict.py

## Results
- Successfully detected fish in underwater images
- Classified coral reefs into healthy and bleached categories
- Identified challenges such as visual similarity and lighting variations

## Key Highlights
- Combined object detection and classification
- Worked with real-world marine datasets
- Explored challenges in underwater image analysis
