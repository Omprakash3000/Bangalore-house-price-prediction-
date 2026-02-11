# # train_bangalore_model.py

import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error


print("Loading Dataset...")

# Load dataset
data = pd.read_csv("bangalore_house_price_dataset.csv")

# -------------------------------
# Basic Data Cleaning
# -------------------------------

# Remove duplicates
data.drop_duplicates(inplace=True)

# Drop missing values
data.dropna(inplace=True)

# -------------------------------
# Features & Target
# -------------------------------

X = data.drop("price", axis=1)
y = data["price"]

categorical_cols = ["area_type", "location"]
numerical_cols = ["total_sqft", "bath", "balcony", "bhk"]

# -------------------------------
# Preprocessing
# -------------------------------

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), categorical_cols),
        ("num", StandardScaler(), numerical_cols)
    ]
)

# -------------------------------
# Strong Model (Random Forest)
# -------------------------------

model = RandomForestRegressor(
    n_estimators=200,
    max_depth=15,
    random_state=42
)

# -------------------------------
# Create Pipeline
# -------------------------------

pipeline = Pipeline(steps=[
    ("preprocessing", preprocessor),
    ("model", model)
])

# -------------------------------
# Train Test Split
# -------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

print("Training Model...")

# Train
pipeline.fit(X_train, y_train)

# -------------------------------
# Evaluation
# -------------------------------

y_pred = pipeline.predict(X_test)

r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)

print("\nModel Performance:")
print("R2 Score:", round(r2, 3))
print("MAE:", round(mae, 3))

# Cross Validation
cv_scores = cross_val_score(pipeline, X, y, cv=5, scoring="r2")

print("Cross Validation R2:", round(cv_scores.mean(), 3))

# -------------------------------
# Save Model
# -------------------------------

joblib.dump(pipeline, "bangalore_house_price_model.pkl")

print("\nModel Saved Successfully as bangalore_house_price_model.pkl")
print("Training Completed Successfully 🚀")
