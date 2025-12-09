# train_eth_fraud_model.py

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix
import xgboost as xgb
import joblib

# ——— 1. Load dataset
df = pd.read_csv("address_data_combined.csv")  # from Ethereum-Fraud-Detection repo

# Basic info
print("Total rows:", df.shape[0])
print(df['FLAG'].value_counts())  # assuming 'FLAG' is the target: 1 = fraud, 0 = legit

# ——— 2. Preprocess  
# Drop columns which are identifiers or not useful
drop_cols = ['Index', 'Address']  # names may vary depending csv
df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors='ignore')

# Separate features and target
X = df.drop(columns=['FLAG'])
y = df['FLAG']

# If you want, you could do basic imputation / normalization here
X = X.fillna(0)

# ——— 3. Split train/test
X_train, X_test, y_train, y_test = train_test_split(X, y,
                                                    test_size=0.2,
                                                    stratify=y,
                                                    random_state=42)

# ——— 4. Train XGBoost
clf = xgb.XGBClassifier(
    use_label_encoder=False,
    eval_metric='logloss',
    n_estimators=500,
    max_depth=8,
    learning_rate=0.05,
    random_state=42
)

clf.fit(X_train, y_train)

# ——— 5. Evaluate
y_pred = clf.predict(X_test)
print("=== Classification Report ===")
print(classification_report(y_test, y_pred))
print("=== Confusion Matrix ===")
print(confusion_matrix(y_test, y_pred))

# ——— 6. Save model
joblib.dump(clf, "eth_fraud_xgb_model.pkl")
print("Model saved as eth_fraud_xgb_model.pkl")
