from flask import Flask, render_template, request, jsonify
import joblib
import os
import re
import numpy as np
from pathlib import Path

app = Flask(__name__)

# Create necessary directories
Path("models").mkdir(exist_ok=True)
Path("data").mkdir(exist_ok=True)

# Sample data path
DATA_PATH = "data/xss_dataset.csv"
MODEL_PATH = "models/xss_model.pkl"
VECTORIZER_PATH = "models/vectorizer.pkl"

def clean_text(text):
    """Basic cleaning for XSS detection"""
    if not text:
        return ""
    text = text.strip().lower()
    text = re.sub(r'\s+', ' ', text)
    return text

def load_or_train_model():
    """Load or train the XSS detection model"""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    import pandas as pd
    
    # Check if model exists
    if os.path.exists(MODEL_PATH) and os.path.exists(VECTORIZER_PATH):
        model = joblib.load(MODEL_PATH)
        vectorizer = joblib.load(VECTORIZER_PATH)
        return model, vectorizer
    
    # Create sample data if it doesn't exist
    if not os.path.exists(DATA_PATH):
        create_sample_data()
    
    # Load and prepare data
    df = pd.read_csv(DATA_PATH)
    df['text'] = df['text'].astype(str).apply(clean_text)
    
    # Split data
    X = df['text']
    y = df['label']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Vectorize text
    vectorizer = TfidfVectorizer(ngram_range=(1, 3), max_features=5000)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    
    # Train model
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_vec, y_train)
    
    # Save model and vectorizer
    joblib.dump(model, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)
    
    return model, vectorizer

def create_sample_data():
    """Create sample XSS and non-XSS data"""
    import pandas as pd
    
    # Sample data
    data = [
        # Non-XSS samples (label 0)
        {"text": "Hello, how are you?", "label": 0},
        {"text": "This is a normal search query", "label": 0},
        {"text": "Please login to continue", "label": 0},
        {"text": "Click here to download", "label": 0},
        
        # XSS samples (label 1)
        {"text": "<script>alert('XSS')</script>", "label": 1},
        {"text": "<img src='x' onerror='alert(1)'>", "label": 1},
        {"text": "javascript:alert('XSS')", "label": 1},
        {"text": "<svg/onload=alert('XSS')>", "label": 1},
    ]
    
    # Create DataFrame and save
    df = pd.DataFrame(data)
    df.to_csv(DATA_PATH, index=False)

# Load or train model when the app starts
model, vectorizer = load_or_train_model()

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        text = data.get('text', '')
        
        if not text:
            return jsonify({"error": "No text provided"}), 400
        
        # Clean and predict
        cleaned_text = clean_text(text)
        X = vectorizer.transform([cleaned_text])
        prediction = model.predict(X)[0]
        probability = model.predict_proba(X)[0][1]  # Probability of being XSS
        
        return jsonify({
            "prediction": int(prediction),
            "probability": float(probability),
            "is_xss": bool(prediction == 1),
            "text": text
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)
