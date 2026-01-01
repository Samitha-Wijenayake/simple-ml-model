import joblib
import numpy as np

# Load trained model
model = joblib.load("model/model.pkl")

# Example input data
sample_data = np.array([[25, 35]])

# Make prediction
prediction = model.predict(sample_data)

print("Prediction result:", prediction)
