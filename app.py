from flask import Flask, render_template, request
import joblib
import numpy as np
import pandas as pd
import io
import base64
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

app = Flask(__name__)

# Load model dan scaler
model = joblib.load('logreg_model.joblib')
scaler = joblib.load('scaler.joblib')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Ambil input dari form
        sex = float(request.form['sex'])
        education = float(request.form['education'])
        marriage = float(request.form['marriage'])
        age = float(request.form['age'])
        
        # Konversi Rupiah ke NT$ (1 NT$ ≈ 470 IDR)
        limit_bal_idr = float(request.form['limit_bal'])
        limit_bal = limit_bal_idr / 470  # Konversi ke NT$
        
        pay_0 = float(request.form['pay_0'])
        
        bill_amt1_idr = float(request.form['bill_amt1'])
        bill_amt1 = bill_amt1_idr / 470  # Konversi ke NT$
        
        pay_amt1_idr = float(request.form['pay_amt1'])
        pay_amt1 = pay_amt1_idr / 470  # Konversi ke NT$
        
        # Buat array input dengan urutan yang sama seperti training
        # Sesuaikan dengan urutan features dalam model
        input_data = np.array([[
            limit_bal, sex, education, marriage, age, pay_0,
            0, 0, 0, 0, 0,  # PAY_2 sampai PAY_6 (default ke 0)
            bill_amt1, 0, 0, 0, 0, 0,  # BILL_AMT1-6 (default ke 0 untuk yang tidak diisi)
            pay_amt1, 0, 0, 0, 0, 0   # PAY_AMT1-6 (default ke 0 untuk yang tidak diisi)
        ]])
        
        # Scaling
        input_scaled = scaler.transform(input_data)
        
        # Prediksi
        prediction = model.predict(input_scaled)[0]
        probability = model.predict_proba(input_scaled)[0, 1] * 100
        
        # Format hasil untuk template
        probability_percent = round(probability, 1)
        
        return render_template('result.html', 
                             prediction=int(prediction),
                             probability=round(probability, 2),
                             probability_percent=probability_percent)
    
    except Exception as e:
        return f"Error: {str(e)}"

@app.route('/metrics')
def metrics():
    try:
        # Load data dan siapkan fitur/label seperti saat training
        df = pd.read_csv('UCI_Credit_Card.csv')
        X = df.drop(columns=['default.payment.next.month', 'ID'])
        y = df['default.payment.next.month']

        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        # Scaling sesuai scaler yang disimpan
        X_test_scaled = scaler.transform(X_test)

        # Prediksi probabilitas dan kelas
        y_pred = model.predict(X_test_scaled)
        y_proba = model.predict_proba(X_test_scaled)[:, 1]

        # Confusion Matrix plot -> base64 dan data mentah
        cm = confusion_matrix(y_test, y_pred)
        fig_cm, ax_cm = plt.subplots(figsize=(5, 4))
        im = ax_cm.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
        ax_cm.set_title('Confusion Matrix')
        plt.colorbar(im, ax=ax_cm)
        tick_marks = np.arange(2)
        ax_cm.set_xticks(tick_marks)
        ax_cm.set_yticks(tick_marks)
        ax_cm.set_xticklabels(['No Default', 'Default'])
        ax_cm.set_yticklabels(['No Default', 'Default'])
        thresh = cm.max() / 2.0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax_cm.text(j, i, format(cm[i, j], 'd'),
                           ha='center', va='center',
                           color='white' if cm[i, j] > thresh else 'black')
        ax_cm.set_ylabel('True label')
        ax_cm.set_xlabel('Predicted label')
        fig_cm.tight_layout()
        buf_cm = io.BytesIO()
        fig_cm.savefig(buf_cm, format='png', bbox_inches='tight')
        plt.close(fig_cm)
        buf_cm.seek(0)
        cm_image = base64.b64encode(buf_cm.getvalue()).decode('utf-8')

        # ROC Curve plot -> base64 dan data mentah
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        auc_score = roc_auc_score(y_test, y_proba)
        fig_roc, ax_roc = plt.subplots(figsize=(5, 4))
        ax_roc.plot(fpr, tpr, label=f'AUC = {auc_score:.3f}')
        ax_roc.plot([0, 1], [0, 1], 'k--', label='Random')
        ax_roc.set_xlabel('False Positive Rate')
        ax_roc.set_ylabel('True Positive Rate')
        ax_roc.set_title('ROC Curve')
        ax_roc.legend(loc='lower right')
        ax_roc.grid(True, alpha=0.3)
        fig_roc.tight_layout()
        buf_roc = io.BytesIO()
        fig_roc.savefig(buf_roc, format='png', bbox_inches='tight')
        plt.close(fig_roc)
        buf_roc.seek(0)
        roc_image = base64.b64encode(buf_roc.getvalue()).decode('utf-8')

        return render_template(
            'metrics.html',
            cm_image=cm_image,
            roc_image=roc_image,
            auc=f"{auc_score:.3f}",
            cm_data=cm.tolist(),
            fpr=fpr.tolist(),
            tpr=tpr.tolist()
        )
    except Exception as e:
        return f"Error membuat grafik: {str(e)}"

if __name__ == '__main__':
    import os
    port = int(os.environ.get('PORT', 5000))
    debug_flag = os.environ.get('DEBUG', 'false').lower() == 'true'
    app.run(host='0.0.0.0', port=port, debug=debug_flag)
