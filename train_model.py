import pandas as pd
import numpy as np
import re
import joblib
import kagglehub
from scipy.sparse import hstack
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.datasets import load_digits
from sklearn.preprocessing import StandardScaler

print("=" * 60)
print("ASSIGNMENT 1: Logistic Regression on CSV & Image Data")
print("=" * 60)

# ==========================================
# PART A: LOGISTIC REGRESSION ON CSV DATA
# ==========================================
print("\n" + "=" * 60)
print("PART A: Logistic Regression on CSV (Tabular) Data")
print("Dataset: Fake and Real News")
print("=" * 60)

# ============ 1. Download Dataset ============
print("Downloading dataset...")
path = kagglehub.dataset_download("clmentbisaillon/fake-and-real-news-dataset")
print(f"Dataset path: {path}")

# ============ 2. Load Data ============
print("Loading data...")
fake = pd.read_csv(f"{path}/Fake.csv")
true = pd.read_csv(f"{path}/True.csv")

fake["label"] = 0  # 0 = Fake
true["label"] = 1  # 1 = Real

df = pd.concat([fake, true], ignore_index=True)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)  # Shuffle

print(f"Total samples: {len(df)}")
print(f"Fake: {len(fake)}, Real: {len(true)}")

# ============ 3. Text Preprocessing ============
def remove_source_leaks(text):
    """Remove source-identifying artifacts that cause data leakage."""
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
    """Extract writing style features that distinguish fake from real news
    regardless of topic/domain. Fake news tends to use more emotional,
    sensational, and informal language patterns."""
    text = str(text)
    words = text.split()
    word_count = max(len(words), 1)
    sentences = re.split(r'[.!?]+', text)
    sentence_count = max(len([s for s in sentences if s.strip()]), 1)

    features = {
        # Fake news uses more exclamation marks
        "exclamation_ratio": text.count('!') / word_count,
        # Fake news uses more ALL CAPS words
        "caps_ratio": sum(1 for w in words if w.isupper() and len(w) > 1) / word_count,
        # Fake news uses more question marks (rhetorical questions)
        "question_ratio": text.count('?') / word_count,
        # Average word length (formal writing uses longer words)
        "avg_word_length": np.mean([len(w) for w in words]) if words else 0,
        # Average sentence length (real news has longer, complex sentences)
        "avg_sentence_length": word_count / sentence_count,
        # Fake news uses more first-person pronouns
        "first_person_ratio": sum(1 for w in text.lower().split()
                                   if w in {'i', 'me', 'my', 'we', 'our', 'us'}) / word_count,
        # Fake news uses more emotional/sensational words
        "sensational_ratio": sum(1 for w in text.lower().split()
                                  if w in {'shocking', 'exposed', 'breaking', 'urgent', 'secret',
                                           'conspiracy', 'banned', 'destroyed', 'evil', 'corrupt',
                                           'bombshell', 'explosive', 'hoax', 'scam', 'alert',
                                           'coverup', 'leaked', 'truth', 'lie', 'lied', 'lies',
                                           'fake', 'rigged', 'busted', 'betrayed', 'insane',
                                           'outrageous', 'disgusting', 'terrifying', 'horrifying'}) / word_count,
        # Text length (real articles tend to be longer and more detailed)
        "text_length": min(word_count / 1000, 3),  # Capped at 3
        # Quote usage (real news uses more direct quotes)
        "quote_ratio": text.count('"') / max(word_count, 1),
        # Number usage (real news includes more statistics/numbers)
        "number_ratio": sum(1 for w in words if any(c.isdigit() for c in w)) / word_count,
    }
    return features

print("Cleaning text (removing source leaks)...")
df["raw_text"] = df["text"].apply(remove_source_leaks)
df["clean_text"] = df["raw_text"].apply(lambda t: clean_text(t))

# ============ 4. Extract Style Features ============
print("Extracting writing style features...")
style_features = df["raw_text"].apply(extract_style_features)
style_df = pd.DataFrame(style_features.tolist())
style_matrix = style_df.values

print(f"Style features: {list(style_df.columns)}")

# ============ 5. TF-IDF Vectorization ============
print("Vectorizing...")
# Use fewer TF-IDF features + bigrams to capture writing patterns, not just topics
tfidf = TfidfVectorizer(max_features=5000, stop_words="english",
                        ngram_range=(1, 2), sublinear_tf=True)
tfidf_matrix = tfidf.fit_transform(df["clean_text"])

# Scale style features so they have meaningful weight vs 5000 TF-IDF features
from sklearn.preprocessing import StandardScaler
style_scaler = StandardScaler()
style_scaled = style_scaler.fit_transform(style_matrix) * 5  # Amplify style signal

# Combine TF-IDF with scaled style features
X = hstack([tfidf_matrix, style_scaled])
y = df["label"]

# ============ 6. Train/Test Split ============
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ============ 7. Train Model ============
print("Training model...")
model = LogisticRegression(max_iter=1000, random_state=42, C=0.5)
model.fit(X_train, y_train)

# ============ 8. Evaluate ============
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"\n{'='*50}")
print(f"ACCURACY: {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"{'='*50}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["FAKE", "REAL"]))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# ============ 9. Save Model & Vectorizer ============
joblib.dump(model, "models/fake_news_model.pkl")
joblib.dump(tfidf, "models/tfidf_vectorizer.pkl")
joblib.dump(style_scaler, "models/style_scaler.pkl")

# Save style feature names for Flask
joblib.dump(list(style_df.columns), "models/style_feature_names.pkl")

stats = {
    "accuracy": round(accuracy * 100, 2),
    "total_samples": len(df),
    "fake_samples": len(fake),
    "real_samples": len(true),
    "report": classification_report(y_test, y_pred, target_names=["FAKE", "REAL"], output_dict=True)
}
joblib.dump(stats, "models/model_stats.pkl")

print("\nCSV model saved to models/fake_news_model.pkl")
print("Vectorizer saved to models/tfidf_vectorizer.pkl")
print("Style features saved to models/style_feature_names.pkl")
print("CSV stats saved to models/model_stats.pkl")

# ==========================================
# PART B: LOGISTIC REGRESSION ON IMAGE DATA
# ==========================================
print("\n" + "=" * 60)
print("PART B: Logistic Regression on Image Data")
print("Dataset: Handwritten Digits (8x8 images)")
print("=" * 60)

# Load digits dataset (8x8 pixel images of handwritten digits 0-9)
print("\nLoading Digits dataset...")
digits = load_digits()
X_img = digits.data  # 1797 samples, 64 features (8x8 flattened)
y_img = digits.target

print(f"Total images: {len(X_img)}")
print(f"Image shape: 8x8 pixels ({X_img.shape[1]} features)")
print(f"Classes: {len(np.unique(y_img))} digits (0-9)")

# Scale pixel features
img_scaler = StandardScaler()
X_img_scaled = img_scaler.fit_transform(X_img)

# Train/test split
X_train_img, X_test_img, y_train_img, y_test_img = train_test_split(
    X_img_scaled, y_img, test_size=0.2, random_state=42
)

print(f"Training set: {len(X_train_img)} images")
print(f"Test set: {len(X_test_img)} images")

# Train Logistic Regression on images
print("\nTraining Logistic Regression on image data...")
img_model = LogisticRegression(max_iter=1000, random_state=42, multi_class='multinomial')
img_model.fit(X_train_img, y_train_img)

# Evaluate
y_pred_img = img_model.predict(X_test_img)
img_accuracy = accuracy_score(y_test_img, y_pred_img)

print(f"\n{'='*50}")
print(f"IMAGE MODEL ACCURACY: {img_accuracy:.4f} ({img_accuracy*100:.2f}%)")
print(f"{'='*50}")
print("\nClassification Report:")
img_report = classification_report(y_test_img, y_pred_img, output_dict=True)
print(classification_report(y_test_img, y_pred_img))
print("Confusion Matrix:")
print(confusion_matrix(y_test_img, y_pred_img))

# Save image model and scaler
joblib.dump(img_model, "models/image_model.pkl")
joblib.dump(img_scaler, "models/image_scaler.pkl")

img_stats = {
    "accuracy": round(img_accuracy * 100, 2),
    "total_images": len(X_img),
    "train_images": len(X_train_img),
    "test_images": len(X_test_img),
    "image_size": "8x8",
    "num_classes": 10,
    "report": img_report,
}
joblib.dump(img_stats, "models/image_stats.pkl")

print("\nImage model saved to models/image_model.pkl")
print("Image scaler saved to models/image_scaler.pkl")
print("Image stats saved to models/image_stats.pkl")

print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)
print(f"Part A (CSV - Fake News):    Accuracy = {accuracy*100:.2f}%")
print(f"Part B (Image - Digits):     Accuracy = {img_accuracy*100:.2f}%")
print("=" * 60)
print("\nDone! Both models ready for Flask integration.")
