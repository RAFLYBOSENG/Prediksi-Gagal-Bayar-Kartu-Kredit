# notebook: train_logreg.ipynb
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
import joblib

# 1. Load dataset (sesuaikan path)
df = pd.read_csv('UCI_Credit_Card.csv')  # ganti nama file sesuai download

# 2. Quick EDA
print(df.shape)
print(df['default.payment.next.month'].value_counts())  # contoh nama kolom target; sesuaikan

# 3. Preprocessing (contoh sederhana)
X = df.drop(columns=['ID','default.payment.next.month'])
y = df['default.payment.next.month']

# encode categorical jika perlu (example):
# X = pd.get_dummies(X, columns=['EDUCATION','MARRIAGE'], drop_first=True)

# 4. Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# 5. Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 6. Train Logistic Regression (basic)
model = LogisticRegression(solver='lbfgs', max_iter=1000, class_weight='balanced')  # gunakan class_weight jika imbalance
model.fit(X_train_scaled, y_train)

# 7. Eval
y_pred = model.predict(X_test_scaled)
y_proba = model.predict_proba(X_test_scaled)[:,1]
print(classification_report(y_test, y_pred))
print("AUC:", roc_auc_score(y_test, y_proba))

# 8. Save model & scaler
joblib.dump(model, 'logreg_model.joblib')
joblib.dump(scaler, 'scaler.joblib')
