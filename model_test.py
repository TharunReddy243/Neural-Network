import numpy as np
import pandas as pd
import tensorflow as tf
import joblib

# Load the saved model
model = tf.keras.models.load_model('Output/house_price_model_optimised.keras')
# Load the saved Scaler
# Without scaler price = 471,249,344.00
# With scaler price = 933,761.50
scaler = joblib.load('Output/scaler_optimised.pkl')

# Create a new house with the exact same 19 features in the exact same order
new_house = pd.DataFrame([{
    'number of bedrooms': 4,
    'number of bathrooms': 3.0,
    'living area': 2500,
    'lot area': 5000,
    'number of floors': 2.0,
    'waterfront present': 0,
    'number of views': 0,
    'condition of the house': 3,
    'grade of the house': 8,
    'Area of the house(excluding basement)': 2000,
    'Area of the basement': 500,
    'house_age': 12,
    'was_renovated': 0,
    'Lattitude': 52.88,
    'Longitude': -114.47,
    'living_area_renov': 2500,
    'lot_area_renov': 5000,
    'Number of schools nearby': 2,
    'Distance from the airport': 550
}])

# Scale the new house and predict
new_house_scaled = scaler.transform(new_house)
prediction = model.predict(new_house_scaled)[0][0]

print(f"Predicted House Price: {prediction:,.2f}")