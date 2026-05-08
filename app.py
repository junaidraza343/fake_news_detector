from flask import Flask, render_template, request, jsonify
import joblib
import re
import numpy as np
from scipy.sparse import hstack

app = Flask(__name__)

# ========== Load CSV (Text) Model ==========
model = joblib.load("models/fake_news_model.pkl")
tfidf = joblib.load("models/tfidf_vectorizer.pkl")
stats = joblib.load("models/model_stats.pkl")
style_feature_names = joblib.load("models/style_feature_names.pkl")
style_scaler = joblib.load("models/style_scaler.pkl")

# ========== Load Image Model ==========
img_model = joblib.load("models/image_model.pkl")
img_scaler = joblib.load("models/image_scaler.pkl")
img_stats = joblib.load("models/image_stats.pkl")


def remove_source_leaks(text):
    text = str(text)
    text = re.sub(r'^[A-Z\s]+ \(Reuters\)\s*[-–—]?\s*', '', text)
    text = re.sub(r'^[A-Z\s]+ \(AP\)\s*[-–—]?\s*', '', text)
    text = re.sub(r'\(Reuters\)', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\(AP\)', '', text, flags=re.IGNORECASE)
    text = re.sub(r'reuters', '', text, flags=re.IGNORECASE)
    text = re.sub(r'21st century wire', '', text, flags=re.IGNORECASE)
    return text


def clean_text(text):
    text = remove_source_leaks(text)
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def extract_style_features(text):
    text = str(text)
    words = text.split()
    word_count = max(len(words), 1)
    sentences = re.split(r'[.!?]+', text)
    sentence_count = max(len([s for s in sentences if s.strip()]), 1)

    features = {
        "exclamation_ratio": text.count('!') / word_count,
        "caps_ratio": sum(1 for w in words if w.isupper() and len(w) > 1) / word_count,
        "question_ratio": text.count('?') / word_count,
        "avg_word_length": np.mean([len(w) for w in words]) if words else 0,
        "avg_sentence_length": word_count / sentence_count,
        "first_person_ratio": sum(1 for w in text.lower().split()
                                   if w in {'i', 'me', 'my', 'we', 'our', 'us'}) / word_count,
        "sensational_ratio": sum(1 for w in text.lower().split()
                                  if w in {'shocking', 'exposed', 'breaking', 'urgent', 'secret',
                                           'conspiracy', 'banned', 'destroyed', 'evil', 'corrupt',
                                           'bombshell', 'explosive', 'hoax', 'scam', 'alert',
                                           'coverup', 'leaked', 'truth', 'lie', 'lied', 'lies',
                                           'fake', 'rigged', 'busted', 'betrayed', 'insane',
                                           'outrageous', 'disgusting', 'terrifying', 'horrifying'}) / word_count,
        "text_length": min(word_count / 1000, 3),
        "quote_ratio": text.count('"') / max(word_count, 1),
        "number_ratio": sum(1 for w in words if any(c.isdigit() for c in w)) / word_count,
    }
    return features


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html", stats=stats, img_stats=img_stats)


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    text = data.get("text", "")

    if not text.strip():
        return jsonify({"error": "Please enter some text"}), 400

    raw_text = remove_source_leaks(text)
    cleaned = clean_text(text)
    tfidf_vec = tfidf.transform([cleaned])

    style = extract_style_features(raw_text)
    style_vec = np.array([[style[name] for name in style_feature_names]])
    style_scaled = style_scaler.transform(style_vec) * 5

    combined = hstack([tfidf_vec, style_scaled])

    prediction = model.predict(combined)[0]
    probability = model.predict_proba(combined)[0]

    confidence = round(max(probability) * 100, 2)

    if confidence < 80:
        label = "UNCERTAIN"
    else:
        label = "REAL" if prediction == 1 else "FAKE"

    result = {
        "prediction": label,
        "confidence": confidence,
        "fake_prob": round(probability[0] * 100, 2),
        "real_prob": round(probability[1] * 100, 2),
    }

    return jsonify(result)


@app.route("/predict-image", methods=["POST"])
def predict_image():
    data = request.get_json()
    pixels = data.get("pixels", [])

    if len(pixels) != 64:
        return jsonify({"error": "Invalid image data. Expected 64 pixel values."}), 400

    pixels_array = np.array(pixels).reshape(1, -1)
    pixels_scaled = img_scaler.transform(pixels_array)

    prediction = img_model.predict(pixels_scaled)[0]
    probabilities = img_model.predict_proba(pixels_scaled)[0]

    confidence = round(float(max(probabilities)) * 100, 2)

    top_indices = np.argsort(probabilities)[::-1][:3]
    top_predictions = [
        {"digit": int(idx), "probability": round(float(probabilities[idx]) * 100, 2)}
        for idx in top_indices
    ]

    return jsonify({
        "prediction": int(prediction),
        "confidence": confidence,
        "top_predictions": top_predictions,
    })


if __name__ == "__main__":
    app.run(debug=True, port=5000)
