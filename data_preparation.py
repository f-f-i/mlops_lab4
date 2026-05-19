import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pickle
import os

os.chdir(os.path.dirname(os.path.abspath(__file__)))
# Загрузка данных
df = pd.read_csv('real_estate.csv')
print(f"Загружено {len(df)} строк")

# 1. Обработка выбросов
Q1 = df['X3 distance to the nearest MRT station'].quantile(0.25)
Q3 = df['X3 distance to the nearest MRT station'].quantile(0.75)
IQR = Q3 - Q1
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR
df['X3 distance to the nearest MRT station'] = df['X3 distance to the nearest MRT station'].clip(lower_bound, upper_bound)

# 2. Создание новых признаков
df['year'] = df['X1 transaction date'].astype(int)
df['month_frac'] = df['X1 transaction date'] - df['year']
df['month'] = (df['month_frac'] * 12).round().astype(int).clip(lower=1, upper=12)

center_lat = df['X5 latitude'].mean()
center_lon = df['X6 longitude'].mean()
df['distance_to_center'] = np.sqrt((df['X5 latitude'] - center_lat)**2 + (df['X6 longitude'] - center_lon)**2)

# Возрастные группы
df['age_group'] = pd.cut(df['X2 house age'], bins=[0, 10, 30, 100], labels=['new', 'old', 'very_old'])

# Категории магазинов
df['store_category'] = pd.cut(df['X4 number of convenience stores'], bins=[-1, 0, 3, 6, 100], labels=['none', 'few', 'moderate', 'many'])

# 3. Кодирование
age_order = {'new': 1, 'old': 2, 'very_old': 3}
df['age_group_encoded'] = df['age_group'].map(age_order)

store_dummies = pd.get_dummies(df['store_category'], prefix='store_cat')
df = pd.concat([df, store_dummies], axis=1)

# 4. Выбор признаков
numeric_features = ['X2 house age', 
                    'X3 distance to the nearest MRT station', 
                    'X4 number of convenience stores',
                    'X5 latitude', 'X6 longitude',
                    'distance_to_center', 'year', 'month']

feature_cols = numeric_features + ['age_group_encoded'] + [col for col in df.columns if col.startswith('store_cat_')]

X = df[feature_cols]
y = df['Y house price of unit area']

# Удаляем строки с пропусками
print(f"До удаления пропусков: {len(X)} строк")
X = X.dropna()
y = y.loc[X.index]  # синхронизируем y с X
print(f"После удаления пропусков: {len(X)} строк")

# 5. Разделение
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 6. Масштабирование
scaler = StandardScaler()
X_train_scaled = X_train.copy()
X_test_scaled = X_test.copy()
X_train_scaled[numeric_features] = scaler.fit_transform(X_train[numeric_features])
X_test_scaled[numeric_features] = scaler.transform(X_test[numeric_features])

# 7. Сохранение
X_train_scaled.to_csv('X_train.csv', index=False)
X_test_scaled.to_csv('X_test.csv', index=False)
y_train.to_csv('y_train.csv', index=False, header=True)
y_test.to_csv('y_test.csv', index=False, header=True)

with open('feature_columns.txt', 'w') as f:
    for col in feature_cols:
        f.write(col + '\n')

with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

print("Подготовка данных завершена!")
print(f"Обучающая выборка: {X_train_scaled.shape}")
print(f"Тестовая выборка: {X_test_scaled.shape}")