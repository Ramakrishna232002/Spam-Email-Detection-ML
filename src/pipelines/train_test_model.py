import pandas as pd
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, f1_score
from xgboost import XGBClassifier


def train_and_select_best_model():
    # -----------------------------
    # Load processed data
    # -----------------------------
    df = pd.read_pickle("/Users/ma-66/Desktop/p1/Spam-Email-Detection-ML/data/processed/processed_data.pkl")

    X = df["text"]
    y = df["label_num"]  # 0 = ham, 1 = spam

    # -----------------------------
    # Train-test split (stratified)
    # -----------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # -----------------------------
    # TF-IDF Vectorization
    # -----------------------------
    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), stop_words="english")
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    results = {}

    # =============================
    # 1️⃣ Naive Bayes
    # =============================
    nb_model = MultinomialNB()
    nb_model.fit(X_train_tfidf, y_train)
    nb_pred = nb_model.predict(X_test_tfidf)
    nb_f1 = f1_score(y_test, nb_pred)
    print("\n================ Naive Bayes =================")
    print(classification_report(y_test, nb_pred))
    results["Naive Bayes"] = nb_f1

    # =============================
    # 2️⃣ SVM (Linear)
    # =============================
    svm_model = LinearSVC(class_weight="balanced")
    svm_model.fit(X_train_tfidf, y_train)
    svm_pred = svm_model.predict(X_test_tfidf)
    svm_f1 = f1_score(y_test, svm_pred)
    print("\n================ SVM =================")
    print(classification_report(y_test, svm_pred))
    results["SVM"] = svm_f1

    # =============================
    # 3️⃣ XGBoost
    # =============================
    xgb_model = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.9,
        colsample_bytree=0.9,
        scale_pos_weight=(y_train.value_counts()[0] / y_train.value_counts()[1]),
        eval_metric="logloss",
        random_state=42
    )
    xgb_model.fit(X_train_tfidf, y_train)
    xgb_pred = xgb_model.predict(X_test_tfidf)
    xgb_f1 = f1_score(y_test, xgb_pred)
    print("\n================ XGBoost =================")
    print(classification_report(y_test, xgb_pred))
    results["XGBoost"] = xgb_f1

    # -----------------------------
    # Select Best Model
    # -----------------------------
    best_model_name = max(results, key=results.get)
    best_model = {"Naive Bayes": nb_model, "SVM": svm_model, "XGBoost": xgb_model}[best_model_name]
    best_f1 = results[best_model_name]

    print("\n🏆 BEST MODEL SELECTED")
    print(f"Model: {best_model_name}")
    print(f"F1 Score: {best_f1:.4f}")

    # -----------------------------
    # Save Best Model & Vectorizer
    # -----------------------------
    BASE_DIR = "/Users/ma-66/Desktop/p1/Spam-Email-Detection-ML/models"
    trained_dir = os.path.join(BASE_DIR, "trained")
    artifacts_dir = os.path.join(BASE_DIR, "artifacts")
    os.makedirs(trained_dir, exist_ok=True)
    os.makedirs(artifacts_dir, exist_ok=True)

    model_path = os.path.join(trained_dir, f"{best_model_name}_spam_model.pkl")
    vectorizer_path = os.path.join(artifacts_dir, "tfidf_vectorizer.pkl")

    joblib.dump(best_model, model_path)
    joblib.dump(vectorizer, vectorizer_path)

    print(f"✅ Model saved at: {model_path}")
    print(f"✅ Vectorizer saved at: {vectorizer_path}")

    return best_model, vectorizer, best_model_name, best_f1


if __name__ == "__main__":
    train_and_select_best_model()
