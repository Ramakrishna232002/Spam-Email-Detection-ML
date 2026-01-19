from fastapi import FastAPI
from pydantic import BaseModel
import os
import joblib

# -----------------------------
# Request schema
# -----------------------------
class EmailRequest(BaseModel):
    text: str

# -----------------------------
# Initialize FastAPI
# -----------------------------
app = FastAPI(title="Spam Email Classifier API")

# -----------------------------
# Load trained model and vectorizer
# -----------------------------
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../"))
MODEL_PATH = os.path.join(BASE_DIR, "models", "trained", "SVM_spam_model.pkl")
VECTORIZER_PATH = os.path.join(BASE_DIR, "models", "artifacts", "tfidf_vectorizer.pkl")

model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VECTORIZER_PATH)

# -----------------------------
# Prediction endpoint
# -----------------------------
@app.post("/predict")
def predict_email(request: EmailRequest):
    email_text = request.text
    X_tfidf = vectorizer.transform([email_text])
    pred = model.predict(X_tfidf)[0]

    # Confidence (for SVM)
    if hasattr(model, "decision_function"):
        score = model.decision_function(X_tfidf)[0]
        confidence = float(abs(score))
    else:
        confidence = 1.0

    return {
        "text": email_text,
        "label": "spam" if pred == 1 else "ham",
        "confidence": round(confidence, 4)
    }


# -----------------------------
# Root endpoint
# -----------------------------
@app.get("/")
def root():
    return {"message": "Spam Email Classifier API is running!"}
