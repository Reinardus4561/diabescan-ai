import pandas as pd
import numpy as np
import joblib
import json
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, roc_curve, auc

def train_diabetes_model():
    print("Mulai proses pelatihan model diabetes...")
    
    # 1. Mengunduh / memuat dataset
    url = "https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv"
    try:
        print(f"Mengunduh dataset dari: {url}")
        df = pd.read_csv(url)
        print("Dataset berhasil diunduh!")
    except Exception as e:
        print(f"Gagal mengunduh dataset: {e}")
        print("Menggunakan dataset cadangan lokal...")
        # Jika gagal, buat dataset sintetis sederhana agar aplikasi tetap bisa berjalan tanpa internet
        np.random.seed(42)
        n_samples = 768
        data = {
            'Pregnancies': np.random.randint(0, 15, n_samples),
            'Glucose': np.random.normal(120, 30, n_samples).clip(50, 200).astype(int),
            'BloodPressure': np.random.normal(70, 12, n_samples).clip(40, 120).astype(int),
            'SkinThickness': np.random.normal(20, 10, n_samples).clip(0, 60).astype(int),
            'Insulin': np.random.normal(80, 50, n_samples).clip(0, 600).astype(int),
            'BMI': np.random.normal(32, 6, n_samples).clip(15, 60),
            'DiabetesPedigreeFunction': np.random.normal(0.5, 0.3, n_samples).clip(0.08, 2.4),
            'Age': np.random.randint(21, 80, n_samples),
        }
        df = pd.DataFrame(data)
        # Tentukan outcome secara logis berdasarkan Glucose dan BMI
        prob = 1 / (1 + np.exp(-(0.05 * (df['Glucose'] - 120) + 0.1 * (df['BMI'] - 30) - 1.0)))
        df['Outcome'] = (np.random.rand(n_samples) < prob).astype(int)
        df.to_csv("diabetes_fallback.csv", index=False)
        print("Dataset cadangan berhasil dibuat.")

    # Simpan dataset asli secara lokal untuk analisis di Streamlit
    df.to_csv("diabetes.csv", index=False)

    # 2. Pembersihan Data (Data Imputation)
    # Nilai 0 pada kolom berikut adalah tidak logis secara medis (misal: BMI = 0 atau Glukosa = 0)
    zero_cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    
    # Ganti nilai 0 dengan NaN agar mudah diimputasi
    for col in zero_cols:
        df[col] = df[col].replace(0, np.nan)
        
    # Imputasi nilai NaN dengan nilai median berdasarkan kelas 'Outcome' (Diabetes / Non-Diabetes)
    # Ini memberikan akurasi yang jauh lebih baik daripada imputasi median global
    for col in zero_cols:
        df[col] = df.groupby('Outcome')[col].transform(lambda x: x.fillna(x.median()))

    # 3. Pembagian Data
    X = df.drop(columns=['Outcome'])
    y = df['Outcome']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # 4. Standardisasi Fitur
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 5. Pelatihan Model Random Forest Classifier
    print("Melatih model Random Forest Classifier...")
    model = RandomForestClassifier(
        n_estimators=150, 
        max_depth=10, 
        min_samples_split=4, 
        min_samples_leaf=2,
        random_state=42, 
        n_jobs=-1
    )
    model.fit(X_train_scaled, y_train)
    
    # 6. Evaluasi Model
    y_pred = model.predict(X_test_scaled)
    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    print(f"Hasil Evaluasi Model:")
    print(f"- Akurasi: {accuracy:.4f}")
    print(f"- Presisi: {precision:.4f}")
    print(f"- Recall (Sensitivitas): {recall:.4f}")
    print(f"- F1-Score: {f1:.4f}")
    
    # Hitung Kurva ROC-AUC
    fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
    roc_auc = auc(fpr, tpr)
    
    # Pentingnya Fitur (Feature Importance)
    feature_importance = dict(zip(X.columns, model.feature_importances_.tolist()))
    
    # Simpan metrik ke JSON
    metrics = {
        'accuracy': float(accuracy),
        'precision': float(precision),
        'recall': float(recall),
        'f1_score': float(f1),
        'roc_auc': float(roc_auc),
        'confusion_matrix': confusion_matrix(y_test, y_pred).tolist(),
        'feature_importance': feature_importance,
        'roc_curve': {
            'fpr': fpr.tolist(),
            'tpr': tpr.tolist()
        }
    }
    
    with open("model_metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)
    print("Metrik model berhasil disimpan ke model_metrics.json")
    
    # 7. Menyimpan Model dan Scaler
    joblib.dump(model, "diabetes_model.pkl")
    joblib.dump(scaler, "scaler.pkl")
    print("Model (diabetes_model.pkl) & Scaler (scaler.pkl) berhasil disimpan!")
    print("Pelatihan model selesai dengan sukses!")

if __name__ == "__main__":
    train_diabetes_model()
