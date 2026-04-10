# 💳 Credit Card Fraud Detection
### AIML Internship Minor Project — InternSelite

## 👤 Student Details
- **Name:** BUDATI ALEKHYA
- **Student ID:** AIML-A6
- **Roll Number:** March-9463
- **Company:** InternSelite
- **Internship:** AIML Internship

## 📌 Project Overview
Detect fraudulent credit card transactions using Machine Learning.
Handles the classic imbalanced dataset problem using SMOTE.

## 🛠️ Tech Stack
- Python, Pandas, NumPy
- Scikit-learn (Logistic Regression, Random Forest)
- Imbalanced-learn (SMOTE)
- Flask (Web App)
- Matplotlib, Seaborn

## 📊 Results
| Model | ROC-AUC |
|---|---|
| Logistic Regression | ~0.97 |
| Random Forest | ~0.99 |

## 🚀 How to Run
1. Install dependencies: `pip install -r requirements.txt`
2. Download dataset from Kaggle and place in `data/` folder
3. Train model: `python fraud_detection.py`
4. Run web app: `cd app && python app.py`
5. Open browser: `http://localhost:5000`
