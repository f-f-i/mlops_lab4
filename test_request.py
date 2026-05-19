import requests
import pandas as pd
import os

os.chdir(os.path.dirname(os.path.abspath(__file__)))

X_train = pd.read_csv('X_train.csv')
sample_features = X_train.iloc[0].tolist()
sample_features = [float(x) for x in sample_features]

print(f"Тестовый запрос с {len(sample_features)} признаками")

response = requests.post(
    'http://localhost:5000/predict',
    json={'features': sample_features}
)

print(f"Статус: {response.status_code}")
print(f"Ответ: {response.json()}")