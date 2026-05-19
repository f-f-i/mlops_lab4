from flask import Flask, request, jsonify
import pickle
import pandas as pd

app = Flask(__name__)

# Загрузка модели
with open('house_price_model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('feature_columns.txt', 'r') as f:
    feature_columns = [line.strip() for line in f.readlines()]

print(f"Модель загружена, признаков: {len(feature_columns)}")

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        
        if 'features' not in data:
            return jsonify({'error': 'Нет поля "features"'}), 400
        
        features = data['features']
        
        if len(features) != len(feature_columns):
            return jsonify({'error': f'Ожидается {len(feature_columns)} признаков'}), 400
        
        input_df = pd.DataFrame([features], columns=feature_columns)
        prediction = model.predict(input_df)
        
        return jsonify({'predicted_price': round(float(prediction[0]), 2)})
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok'})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)