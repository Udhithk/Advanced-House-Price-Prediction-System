import pickle
import pandas as pd

def load_model():
    with open("models/pipeline.pkl", "rb") as f:
        return pickle.load(f)

def predict_price(model, features):
    columns = ['bedrooms', 'bathrooms', 'sqft_living', 'sqft_lot', 
               'floors', 'waterfront', 'view', 'condition', 
               'grade', 'yr_built', 'house_age']
    
    df = pd.DataFrame([features], columns=columns)
    
    return model.predict(df)[0]