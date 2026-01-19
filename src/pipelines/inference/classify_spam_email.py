import os
import joblib

class EmailClassifier:
    def __init__(self, model_name="SVM"):
        """
        Load the trained model and TF-IDF vectorizer
        """
        # -----------------------------
        # Paths to saved model & vectorizer
        # -----------------------------
        BASE_DIR = "/Users/ma-66/Desktop/p1/Spam-Email-Detection-ML/models"
        model_path = os.path.join(BASE_DIR, "trained", f"{model_name}_spam_model.pkl")
        vectorizer_path = os.path.join(BASE_DIR, "artifacts", "tfidf_vectorizer.pkl")

        # -----------------------------
        # Load model & vectorizer
        # -----------------------------
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found at {model_path}")
        if not os.path.exists(vectorizer_path):
            raise FileNotFoundError(f"Vectorizer not found at {vectorizer_path}")

        self.model = joblib.load(model_path)
        self.vectorizer = joblib.load(vectorizer_path)

    def predict(self, email_text: str) -> dict:
        """
        Predict if an email is spam or ham
        Returns a label and confidence score
        """
        X_tfidf = self.vectorizer.transform([email_text])
        pred = self.model.predict(X_tfidf)[0]

        # Confidence score for SVM
        if hasattr(self.model, "decision_function"):
            score = self.model.decision_function(X_tfidf)[0]
            confidence = float(abs(score))
        else:
            confidence = 1.0

        return {
            "label": "spam" if pred == 1 else "ham",
            "confidence": round(confidence, 4)
        }


# -----------------------------
# Example usage
# -----------------------------
if __name__ == "__main__":
    classifier = EmailClassifier()

    sample_emails = [
        "Congratulations! You won a free ticket.",
        "Please find attached the meeting agenda.",
        "Claim your free prize now!!!",
        "Your invoice for last month is attached.",
        "Limited time offer! Click here to claim."
    ]

    for email in sample_emails:
        result = classifier.predict(email)
        print(f"Email: {email}\nPrediction: {result}\n")
