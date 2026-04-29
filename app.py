"""
Eye Disease Classification Web App
Flask application for predicting eye diseases from retinal images
"""

import os
import io
from flask import Flask, render_template, request, jsonify
from PIL import Image
import torch
import torch.nn as nn
from torchvision import transforms, models
import numpy as np

app = Flask(__name__)

# Configuration
IMG_SIZE = 224
CLASS_NAMES = ['Normal', 'Diabetic Retinopathy', 'Cataract', 'Glaucoma']
MODEL_PATH = './outputs/models/eye_disease_mobilenetv2_final.pth'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load model
model = None

def load_model():
    """Load the trained model."""
    global model
    try:
        # Build model architecture
        base_model = models.mobilenet_v2(weights=None)
        num_features = base_model.classifier[1].in_features
        base_model.classifier = nn.Identity()
        
        model = nn.Sequential(
            base_model,
            nn.Linear(num_features, 256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, 4)
        )
        
        # Load weights if available
        if os.path.exists(MODEL_PATH):
            model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
            print(f"Model loaded from {MODEL_PATH}")
        else:
            print(f"Model file not found at {MODEL_PATH}. Using untrained model.")
        
        model = model.to(DEVICE)
        model.eval()
        return True
    except Exception as e:
        print(f"Error loading model: {e}")
        return False

# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def predict_image(image):
    """Make prediction on an image."""
    if model is None:
        return None
    
    try:
        # Preprocess
        img_tensor = transform(image).unsqueeze(0).to(DEVICE)
        
        # Predict
        with torch.no_grad():
            outputs = model(img_tensor)
            probs = torch.softmax(outputs, dim=1)[0].cpu().numpy()
        
        idx = np.argmax(probs)
        
        result = {
            'predicted_class': CLASS_NAMES[idx],
            'confidence': float(probs[idx]),
            'all_probabilities': {cn: float(p) for cn, p in zip(CLASS_NAMES, probs)}
        }
        return result
    except Exception as e:
        print(f"❌ Prediction error: {e}")
        return None

@app.route('/')
def home():
    """Home page."""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handle image upload and prediction."""
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    try:
        # Read image
        image_bytes = file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        
        # Make prediction
        result = predict_image(image)
        
        if result is None:
            return jsonify({'error': 'Prediction failed'}), 500
        
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/health')
def health():
    """Health check endpoint."""
    return jsonify({'status': 'ok', 'model_loaded': model is not None})

if __name__ == '__main__':
    load_model()
    app.run(debug=True, host='0.0.0.0', port=5000)
