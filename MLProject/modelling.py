import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression


# 1. Memuat dataset yang telah dibersihkan
df = pd.read_csv('houseprices_preprocessing/house_prices_clean.csv')

# 2. Memisahkan Fitur (X) dan Target (y)
X = df.drop(columns=['SalePrice'])
y = df['SalePrice']

# 3. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Mengaktifkan MLflow Autolog (Wajib kriteria Basic)
mlflow.sklearn.autolog()

# 5. Eksekusi Training Model
if __name__ == '__main__':
    with mlflow.start_run(run_name="LinearRegression_Baseline"):
        print("Sedang melatih model...")
        model = LinearRegression()
        model.fit(X_train, y_train)

        # Evaluasi singkat
        score = model.score(X_test, y_test)
        print(f"Pelatihan selesai. R^2 Score: {score:.4f}")