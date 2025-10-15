import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score, roc_curve
from sklearn.metrics import ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import joblib

# Load model dan scaler yang sudah dilatih
model = joblib.load('logreg_model.joblib')
scaler = joblib.load('scaler.joblib')

# Load dataset untuk testing
df = pd.read_csv("UCI_Credit_Card.csv")
X = df.drop(columns=['default.payment.next.month', 'ID'])
y = df['default.payment.next.month']

# Split data (gunakan split yang sama seperti training)
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Preprocessing test data
X_test_scaled = scaler.transform(X_test)

# Prediksi
y_pred = model.predict(X_test_scaled)
y_proba = model.predict_proba(X_test_scaled)[:, 1]

# Evaluasi model
print("=== CLASSIFICATION REPORT ===")
print(classification_report(y_test, y_pred))

print(f"\n=== ROC AUC SCORE ===")
print(f"AUC Score: {roc_auc_score(y_test, y_proba):.3f}")

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot()
plt.title('Confusion Matrix')
plt.show()

# ROC Curve
fpr, tpr, th = roc_curve(y_test, y_proba)
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, label=f'AUC = {roc_auc_score(y_test,y_proba):.3f}')
plt.plot([0,1],[0,1], 'k--', label='Random Classifier')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.legend()
plt.grid(True)
plt.show()
