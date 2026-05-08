# Assignment 1: Logistic Regression

Implementation of Logistic Regression on two types of data: CSV (tabular) and Image data.

## Project: Fake News Detector + Digit Recognition

### Part A: CSV Data - Fake News Detection
- **Dataset:** Fake and Real News Dataset (Kaggle) — 44,898 articles
- **Algorithm:** Logistic Regression
- **Features:** TF-IDF (5,000 features) + 10 writing style features
- **Accuracy:** 98.11%

### Part B: Image Data - Handwritten Digit Recognition
- **Dataset:** Sklearn Digits Dataset — 1,797 images (8x8 pixels)
- **Algorithm:** Logistic Regression (Multinomial)
- **Features:** 64 pixel values (flattened 8x8)
- **Accuracy:** 97.22%

## Tech Stack
- Python, Scikit-Learn, Flask
- TF-IDF Vectorizer, StandardScaler
- HTML/CSS/JavaScript frontend

## How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train models
python3 train_model.py

# 3. Run Flask app
python3 app.py
```

App runs at: http://127.0.0.1:5000

## Project Structure
```
fake_news_detector/
├── train_model.py          # Trains Logistic Regression on CSV + Image data
├── app.py                  # Flask backend with /predict and /predict-image routes
├── requirements.txt
├── models/                 # Saved models and stats
├── templates/
│   ├── index.html          # Main page with CSV and Image tabs
│   └── dashboard.html      # Model performance dashboard
└── static/
    ├── css/style.css
    └── js/main.js
```

## Features
- Tab-based interface for CSV and Image prediction
- Drawing canvas for handwritten digit input
- Confidence scores and probability bars
- Dashboard with detailed metrics (precision, recall, F1-score)
