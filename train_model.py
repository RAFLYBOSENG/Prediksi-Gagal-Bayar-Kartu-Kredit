import pandas as pd

# Contoh: load dataset
df = pd.read_csv("UCI_Credit_Card.csv")

# Lihat beberapa baris pertama
print(df.head())
# Pisahkan target (y) dan fitur (X)
y = df['default.payment.next.month']
X = df.drop(columns=['default.payment.next.month', 'ID'])  # kolom 'ID' dihapus karena tidak berguna
# Deteksi otomatis tipe data numerik dan kategorikal
num_features = X.select_dtypes(include=['int64', 'float64']).columns
cat_features = X.select_dtypes(exclude=['int64', 'float64']).columns

print("Fitur numerik:")
print(num_features)
print("\nFitur kategorikal:")
print(cat_features)
# Tentukan fitur kategorikal secara manual
cat_features = ['SEX', 'EDUCATION', 'MARRIAGE', 
                'PAY_0', 'PAY_2', 'PAY_3', 'PAY_4', 'PAY_5', 'PAY_6']

# Sisanya dianggap fitur numerik
num_features = [col for col in X.columns if col not in cat_features]

print("Fitur numerik:", num_features)
print("\nFitur kategorikal:", cat_features)
# Subset data
X_num = X[num_features]
X_cat = X[cat_features]

print("Contoh fitur numerik:")
print(X_num.head())

print("\nContoh fitur kategorikal:")
print(X_cat.head())

