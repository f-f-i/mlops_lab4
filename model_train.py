import pandas as pd
import pickle
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
import os

os.chdir(os.path.dirname(os.path.abspath(__file__)))

# Загрузка данных
X_train = pd.read_csv('X_train.csv')
y_train = pd.read_csv('y_train.csv').values.ravel()
X_test = pd.read_csv('X_test.csv')
y_test = pd.read_csv('y_test.csv').values.ravel()

print(f"Обучающая выборка: {X_train.shape}")
print(f"Тестовая выборка: {X_test.shape}")

# Обучение
model = LinearRegression()
model.fit(X_train, y_train)

# Оценка
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Качество модели:")
print(f"MAE: {mae:.2f}")
print(f"R2: {r2:.3f}")

# Сохранение
with open('house_price_model.pkl', 'wb') as f:
    pickle.dump(model, f)

print("Модель сохранена")