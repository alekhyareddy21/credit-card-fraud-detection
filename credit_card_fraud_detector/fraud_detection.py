# ============================================================
#  Credit Card Fraud Detection - Main ML Pipeline
#  Author  : Your Name
#  Project : AIML Internship Minor Project
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, roc_curve, accuracy_score)
from imblearn.over_sampling import SMOTE
import joblib
import os

# ─────────────────────────────────────────────
# STEP 1 : Load Dataset
# ─────────────────────────────────────────────
def load_data(filepath='data/creditcard.csv'):
    """Load the credit card dataset."""
    print("📂 Loading dataset...")
    df = pd.read_csv(filepath)
    print(f"✅ Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    return df


# ─────────────────────────────────────────────
# STEP 2 : Exploratory Data Analysis (EDA)
# ─────────────────────────────────────────────
def perform_eda(df):
    """Basic EDA on the dataset."""
    print("\n📊 Performing EDA...")
    print(df.head())
    print("\nDataset Info:")
    print(df.info())
    print("\nMissing Values:", df.isnull().sum().sum())

    # Class distribution
    fraud_count   = df['Class'].value_counts()
    fraud_percent = df['Class'].value_counts(normalize=True) * 100
    print(f"\n🔍 Class Distribution:")
    print(f"   Legitimate : {fraud_count[0]} ({fraud_percent[0]:.2f}%)")
    print(f"   Fraudulent : {fraud_count[1]} ({fraud_percent[1]:.2f}%)")

    # Plot class distribution
    plt.figure(figsize=(6, 4))
    sns.countplot(x='Class', data=df, palette=['#2ecc71', '#e74c3c'])
    plt.title('Class Distribution (0=Legitimate, 1=Fraud)')
    plt.savefig('data/class_distribution.png', bbox_inches='tight')
    plt.close()
    print("📈 Plot saved → data/class_distribution.png")

    # Correlation heatmap (sample features)
    plt.figure(figsize=(12, 8))
    corr = df[['V1','V2','V3','V4','V5','Amount','Class']].corr()
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm')
    plt.title('Feature Correlation Heatmap')
    plt.savefig('data/correlation_heatmap.png', bbox_inches='tight')
    plt.close()
    print("📈 Plot saved → data/correlation_heatmap.png")


# ─────────────────────────────────────────────
# STEP 3 : Preprocessing
# ─────────────────────────────────────────────
def preprocess(df):
    """Scale features and handle class imbalance using SMOTE."""
    print("\n⚙️  Preprocessing data...")

    # Scale 'Amount' and 'Time'
    scaler = StandardScaler()
    df['scaled_amount'] = scaler.fit_transform(df[['Amount']])
    df['scaled_time']   = scaler.fit_transform(df[['Time']])
    df.drop(['Amount', 'Time'], axis=1, inplace=True)

    X = df.drop('Class', axis=1)
    y = df['Class']

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"   Train size : {X_train.shape[0]}")
    print(f"   Test size  : {X_test.shape[0]}")

    # SMOTE to handle imbalance
    print("   Applying SMOTE to balance classes...")
    sm = SMOTE(random_state=42)
    X_train_res, y_train_res = sm.fit_resample(X_train, y_train)
    print(f"   After SMOTE → {y_train_res.value_counts().to_dict()}")

    return X_train_res, X_test, y_train_res, y_test


# ─────────────────────────────────────────────
# STEP 4 : Train Models
# ─────────────────────────────────────────────
def train_models(X_train, y_train):
    """Train Logistic Regression and Random Forest models."""
    print("\n🤖 Training models...")

    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Random Forest'      : RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    }

    trained = {}
    for name, model in models.items():
        print(f"   Training {name}...")
        model.fit(X_train, y_train)
        trained[name] = model
        print(f"   ✅ {name} trained!")

    return trained


# ─────────────────────────────────────────────
# STEP 5 : Evaluate Models
# ─────────────────────────────────────────────
def evaluate_models(models, X_test, y_test):
    """Evaluate all models and print metrics."""
    print("\n📋 Evaluating models...\n")
    best_model = None
    best_auc   = 0

    for name, model in models.items():
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_prob)

        print(f"{'='*45}")
        print(f"  Model  : {name}")
        print(f"  Accuracy : {acc:.4f}")
        print(f"  ROC-AUC  : {auc:.4f}")
        print(f"\n{classification_report(y_test, y_pred)}")

        # Confusion Matrix
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=['Legit','Fraud'],
                    yticklabels=['Legit','Fraud'])
        plt.title(f'Confusion Matrix — {name}')
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        fname = f"data/confusion_matrix_{name.replace(' ','_')}.png"
        plt.savefig(fname, bbox_inches='tight')
        plt.close()
        print(f"📈 Confusion matrix saved → {fname}")

        if auc > best_auc:
            best_auc   = auc
            best_model = (name, model)

    print(f"\n🏆 Best Model: {best_model[0]} with AUC = {best_auc:.4f}")
    return best_model[1]


# ─────────────────────────────────────────────
# STEP 6 : Feature Importance
# ─────────────────────────────────────────────
def plot_feature_importance(model, X_train):
    """Plot feature importances for Random Forest."""
    if hasattr(model, 'feature_importances_'):
        importances = pd.Series(model.feature_importances_, index=X_train.columns)
        top15 = importances.nlargest(15)
        plt.figure(figsize=(8, 6))
        top15.sort_values().plot(kind='barh', color='#3498db')
        plt.title('Top 15 Feature Importances')
        plt.xlabel('Importance Score')
        plt.savefig('data/feature_importance.png', bbox_inches='tight')
        plt.close()
        print("📈 Feature importance plot saved → data/feature_importance.png")


# ─────────────────────────────────────────────
# STEP 7 : Save Model
# ─────────────────────────────────────────────
def save_model(model, path='models/fraud_model.pkl'):
    """Save the trained model."""
    os.makedirs('models', exist_ok=True)
    joblib.dump(model, path)
    print(f"\n💾 Model saved → {path}")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == '__main__':
    # NOTE: Download dataset from Kaggle first!
    # https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
    # Place creditcard.csv inside the 'data/' folder

    df = load_data('data/creditcard.csv')
    perform_eda(df)
    X_train, X_test, y_train, y_test = preprocess(df)
    models  = train_models(X_train, y_train)
    best    = evaluate_models(models, X_test, y_test)
    plot_feature_importance(best, X_train)
    save_model(best)
    print("\n✅ All done! Run app/app.py to launch the web app.")
