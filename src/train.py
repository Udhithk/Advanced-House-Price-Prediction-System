import pandas as pd
import pickle
import os

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import r2_score
from xgboost import XGBRegressor

os.makedirs("models", exist_ok=True)

# Load data
df = pd.read_csv("data/data.csv")

# Select more features
df = df[['price', 'bedrooms', 'bathrooms', 'sqft_living', 
         'sqft_lot', 'floors', 'waterfront', 'view', 
         'condition', 'grade', 'yr_built']]

# Feature engineering
df['house_age'] = 2024 - df['yr_built']

# Remove outliers
df = df[(df['price'] > df['price'].quantile(0.01)) & 
        (df['price'] < df['price'].quantile(0.99))]

# Split
X = df.drop('price', axis=1)
y = df['price']

cat_cols = ['waterfront', 'view', 'condition', 'grade']
num_cols = ['bedrooms', 'bathrooms', 'sqft_living', 
            'sqft_lot', 'floors', 'yr_built', 'house_age']

# Preprocessing
preprocessor = ColumnTransformer([
    ('num', StandardScaler(), num_cols),
    ('cat', OneHotEncoder(handle_unknown='ignore'), cat_cols)
])

# Model
model = XGBRegressor(objective='reg:squarederror', random_state=42)

# Pipeline
pipeline = Pipeline([
    ('prep', preprocessor),
    ('model', model)
])

# Hyperparameter tuning
params = {
    'model__n_estimators': [100, 200],
    'model__max_depth': [3, 5],
    'model__learning_rate': [0.05, 0.1]
}

grid = GridSearchCV(pipeline, params, cv=3, scoring='r2', n_jobs=-1)

# Train
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

grid.fit(X_train, y_train)

best_model = grid.best_estimator_

# Evaluate
y_pred = best_model.predict(X_test)
print("Best Params:", grid.best_params_)
print("R2 Score:", r2_score(y_test, y_pred))

# Save model
with open("models/pipeline.pkl", "wb") as f:
    pickle.dump(best_model, f)

print("✅ Model saved successfully!")