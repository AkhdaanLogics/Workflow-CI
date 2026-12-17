import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score
# Mengimpor modul preprocessing dari folder sebelah
import sys
sys.path.append('../../preprocessing')
from automate_siswa import preprocess_data

if __name__ == '__main__':
    # Mempersiapkan data menggunakan script otomatisasi
    X_train, X_test, y_train, y_test = preprocess_data()
    
    # Set experiment name
    mlflow.set_experiment("Model_Klasifikasi_Iris_Basic")
    
    with mlflow.start_run():
        # Mengaktifkan autolog untuk kriteria basic
        mlflow.sklearn.autolog()
        
        # Menggunakan model default
        model = RandomForestClassifier(random_state=42)
        model.fit(X_train, y_train)
        
        # Prediksi
        predictions = model.predict(X_test)
        accuracy = accuracy_score(y_test, predictions)
        
        print(f"Pelatihan model dasar selesai! Akurasi: {accuracy:.4f}")