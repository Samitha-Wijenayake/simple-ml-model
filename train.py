# Import required libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import joblib

# 1. Load dataset
data = pd.read_csv("data/dataset.csv")

# 2. Split features and label
X = data[['feature1', 'feature2']]
y = data['label']

# 3. Split into training and testing data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# 4. Train machine learning model
model = LogisticRegression()
model.fit(X_train, y_train)

# 5. Save trained model
joblib.dump(model, "model/model.pkl")

print("Model trained and saved successfully!")
