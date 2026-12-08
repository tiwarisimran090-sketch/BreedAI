# 🐄 BreedAI – Cattle Breed Recognition System

## About the Project
BreedAI is an AI-based cattle breed recognition system that uses Deep Learning and Transfer Learning to identify cattle breeds from images.

The project uses the EfficientNetB0 architecture pretrained on ImageNet to build an image classification model.

## Supported Cattle Breeds
- Bargur
- Gir
- Hallikar
- Ongole
- Tharparkar

## Technologies Used
- Python
- TensorFlow
- Keras
- NumPy
- EfficientNetB0
- Deep Learning
- Transfer Learning

## Model Architecture
- Pretrained Model: EfficientNetB0
- Input Image Size: 224 × 224
- Global Average Pooling
- Dropout Layer
- Softmax Classification Output
- Optimizer: Adam

## Project Structure
```text
BreedAI/
├── dataset/
│   └── raw/
├── model.py
├── train.py
├── predict.py
├── class_names.json
├── requirements.txt
├── README.md
└── .gitignore
```

## How to Train
1. Place the breed-wise image folders inside `dataset/raw/`.
2. Install dependencies:
   `pip install -r requirements.txt`
3. Run:
   `python train.py`

## Prediction
After training, run the prediction script with an image path:
`python predict.py path/to/image.jpg`

## Current Development Status
- Project structure: Completed
- Model architecture: Prepared
- Training pipeline: Prepared
- Dataset integration: Pending
- Model training and evaluation: Pending
- Actual breed prediction: Pending

## Future Scope
- Add more Indian cattle breeds.
- Improve classification accuracy through model training and fine-tuning.
- Extend support to buffalo breeds.
- Develop a user-friendly prediction interface.

  ## Live API

API URL: https://breedai-15us.onrender.com

API Documentation: https://breedai-15us.onrender.com/docs

## Prediction

Upload a cattle image through the `/predict` endpoint to get:
- Predicted cattle breed
- Confidence score
- Top 3 breed predictions

---
**BreedAI – AI-Powered Cattle Breed Recognition**
