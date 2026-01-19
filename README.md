# Spam-Email-Detechion-ML
Verifying emails if it is spam or not

## 🔹 Project Structure
```text
+-----------------+       +------------------------+
|  data/raw CSV   | ----> | data/processed/        |
|  emails         |       | processed_data.pkl     |
+-----------------+       +------------------------+
        |
        v
+--------------------------+
| src/pipelines/train_test_model |
| - Train Naive Bayes, SVM, XGBoost |
| - Evaluate models         |
| - Select best model (SVM) |
| - Save model & vectorizer |
+--------------------------+
        |
        v
+-----------------+       +----------------------+
| models/trained  |       | models/artifacts     |
| SVM_spam_model.pkl |    | tfidf_vectorizer.pkl |
+-----------------+       +----------------------+
        |
        v
+-------------------------------+
| src/pipelines/inference       |
| classify_spam_email.py        |
| - Load model & vectorizer     |
| - Predict spam/ham            |
+-------------------------------+
        |
        v
+-----------------+
| backend/app.py  |
| - FastAPI API   |
| - /predict POST |
+-----------------+
        |
        v
+-----------------+
| frontend/index.html |
| - Input email text  |
| - Show prediction   |
+-----------------+
```

## 🛠 Tech Stack
- **Backend**: Python, FastAPI
- **Machine Learning**: scikit-learn / pandas / numpy
- **Deployment / Dev**: Uvicorn, npm

### 2. Backend Setup
```bash
# Navigate to backend folder
cd backend
 
# Install Python dependencies
pip install -r requirements.txt
 
# Run FastAPI server
PYTHONPATH=. uvicorn main:app --reload
```

## 🧩 ML Pipeline
 
1. User inputs are collected from the React UI.
2. FastAPI backend:
    - Maps categorical values
    - Applies saved encoders
    - Loads trained XGBoost model
3. Model predicts price (log-scale → inverse transformed).
4. Prediction returned as JSON to frontend.

## 👨‍💻 Author

- Ramakrishna Tagore
- Machine Learning|Data Scientist