from flask import Flask, jsonify, request
from pymongo import MongoClient
import pandas as pd
import numpy as np
import pickle
import os
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv1D, Flatten, Dropout
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score

app = Flask(__name__)

# MongoDB setup
client = MongoClient('mongodb://localhost:27017/')
db = client['HealthcareDB']
data_col = db['HealthcareData']
metrics_col = db['ModelMetrics']
prediction_col = db['Predictions']

DATA_FILE = "healthcare_data.csv"
MODEL_FILE = "healthcare_cnn_model.h5"
SCALER_FILE = "scaler.pkl"
ENCODER_FILE = "label_encoder.pkl"

@app.route('/')
def home():
    return jsonify({"message": "🏥 Welcome to Healthcare CNN Prediction API!"})

@app.route('/upload_csv', methods=['POST'])
def upload_csv():
    file = request.files.get('file')
    if not file:
        return jsonify({"error": "No file uploaded"}), 400

    df = pd.read_csv(file)
    if df.empty:
        return jsonify({"error": "CSV file is empty"}), 400

    # Store in MongoDB
    df_records = df.to_dict(orient='records')
    data_col.delete_many({})
    data_col.insert_many(df_records)

    # Save locally for training
    df.to_csv(DATA_FILE, index=False)

    return jsonify({"message": "CSV uploaded & stored", "records": len(df_records)})

@app.route('/getData', methods=['GET'])
def get_all_data():
    result = []
    for doc in data_col.find():
        doc['_id'] = str(doc['_id'])
        result.append(doc)
    return jsonify(result)

@app.route('/train', methods=['GET'])
def train_model():
    if not os.path.exists(DATA_FILE):
        return jsonify({"error": "No dataset uploaded"}), 400

    df = pd.read_csv(DATA_FILE)

    # Assume last column is target
    target_col = df.columns[-1]
    X = df.drop(columns=[target_col])
    y = df[target_col]

    # Encode labels
    le = LabelEncoder()
    y = le.fit_transform(y)
    y = to_categorical(y)

    # Scale features
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    # CNN expects 3D input: (samples, timesteps, features)
    X = np.expand_dims(X, axis=2)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # CNN Model
    model = Sequential([
        Conv1D(64, 2, activation='relu', input_shape=(X.shape[1], 1)),
        Dropout(0.2),
        Conv1D(32, 2, activation='relu'),
        Flatten(),
        Dense(64, activation='relu'),
        Dense(y.shape[1], activation='softmax')
    ])

    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    model.fit(X_train, y_train, epochs=20, batch_size=16, verbose=0)

    # Evaluate
    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    accuracy_percent = round(acc * 100, 2)

    # Save model & preprocessors
    model.save(MODEL_FILE)
    with open(SCALER_FILE, "wb") as f:
        pickle.dump(scaler, f)
    with open(ENCODER_FILE, "wb") as f:
        pickle.dump(le, f)

    # Store metrics
    metrics_col.delete_many({})
    metrics_col.insert_one({
        "model": "CNN",
        "accuracy_percent": accuracy_percent,
        "loss": float(loss)
    })

    return jsonify({
        "message": "CNN trained successfully",
        "accuracy_percent": accuracy_percent,
        "loss": round(float(loss), 4),
        "target_column": target_col,
        "classes": list(le.classes_)
    })

@app.route('/getModelData', methods=['GET'])
def get_model_metrics():
    result = []
    for doc in metrics_col.find():
        doc['_id'] = str(doc['_id'])
        result.append(doc)
    return jsonify(result)

@app.route('/predict', methods=['POST'])
def predict_patient():
    if not os.path.exists(MODEL_FILE):
        return jsonify({"error": "Model not trained"}), 400

    input_data = request.get_json()
    if not isinstance(input_data, dict):
        return jsonify({"error": "Invalid input format"}), 400

    # Load preprocessors & model
    scaler = pickle.load(open(SCALER_FILE, "rb"))
    le = pickle.load(open(ENCODER_FILE, "rb"))
    model = tf.keras.models.load_model(MODEL_FILE)

    # Ensure correct feature order
    df = pd.read_csv(DATA_FILE)
    target_col = df.columns[-1]
    feature_cols = df.drop(columns=[target_col]).columns

    if not all(col in input_data for col in feature_cols):
        return jsonify({"error": f"Missing fields. Required: {list(feature_cols)}"}), 400

    features = np.array([[input_data[col] for col in feature_cols]])
    features = scaler.transform(features)
    features = np.expand_dims(features, axis=2)

    pred_probs = model.predict(features)
    pred_class_idx = np.argmax(pred_probs, axis=1)[0]
    pred_class = le.inverse_transform([pred_class_idx])[0]
    pred_confidence = round(float(np.max(pred_probs)) * 100, 2)

    # Store prediction in MongoDB
    mongo_data = input_data.copy()
    mongo_data['predicted_disease'] = pred_class
    mongo_data['confidence_percent'] = pred_confidence
    inserted = prediction_col.insert_one(mongo_data)

    return jsonify({
        "prediction": pred_class,
        "confidence_percent": pred_confidence,
        "mongo_id": str(inserted.inserted_id),
        "input": input_data
    })

@app.route('/predictions', methods=['GET'])
def get_predictions():
    result = []
    for doc in prediction_col.find():
        doc['_id'] = str(doc['_id'])
        result.append(doc)
    return jsonify(result)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
