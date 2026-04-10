# 💳 Credit Card Fraud Detection
### AIML Internship Minor Project

---

## 📌 Project Overview
Detect fraudulent credit card transactions using Machine Learning.  
Handles the classic **imbalanced dataset** problem using **SMOTE**.

## 🛠️ Tech Stack
- Python, Pandas, NumPy
- Scikit-learn (Logistic Regression, Random Forest)
- Imbalanced-learn (SMOTE)
- Flask (Web App)
- Matplotlib, Seaborn

## 📁 Folder Structure
```
credit_card_fraud_detector/
├── data/                    ← Put creditcard.csv here
├── models/                  ← Trained model saved here
├── notebooks/
│   └── fraud_detection.ipynb
├── app/
│   ├── app.py               ← Flask web app
│   └── templates/
│       └── index.html
├── fraud_detection.py       ← Main ML pipeline
├── requirements.txt
└── README.md
```

## 🚀 How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Download Dataset
- Go to: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
- Download `creditcard.csv`
- Place it inside the `data/` folder

### 3. Train the Model
```bash
python fraud_detection.py
```

### 4. Launch Web App
```bash
cd app
python app.py
```
Open browser → http://localhost:5000

## 📊 Results
| Model               | ROC-AUC |
|---------------------|---------|
| Logistic Regression | ~0.97   |
| Random Forest       | ~0.99   |

## 🔑 Key Concepts Learned
- Handling imbalanced datasets (SMOTE)
- Random Forest for classification
- Model evaluation with ROC-AUC, Precision, Recall
- Flask deployment

## 👤 Author
Your Name — AIML Internship 2024
