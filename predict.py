import pandas as pd
import numpy as np
import joblib
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


df = pd.read_csv('Training-data/housing.csv')

# Right now, Renovation Year has a lot of 0s (for houses never renovated) mixed with years like 2015, which can confuse a neural network

# Engineer the new features BEFORE selecting X
df['house_age'] = 2026 - df['Built Year']
df['was_renovated'] = (df['Renovation Year'] > 0).astype(int)

# Update wanted_features to use the new columns instead of the old year columns
wanted_features = [
    'number of bedrooms',
    'number of bathrooms',
    'living area',
    'lot area',
    'number of floors',
    'waterfront present',
    'number of views',
    'condition of the house',
    'grade of the house',
    'Area of the house(excluding basement)',
    'Area of the basement',
    'house_age',
    'was_renovated',
    # 'Built Year',
    # 'Renovation Year',
    'Lattitude',
    'Longitude',
    'living_area_renov',
    'lot_area_renov',
    'Number of schools nearby',
    'Distance from the airport'
]

X = df[wanted_features]
y = df['Price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state= 42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = Sequential() # model that allows to create layers

# input layer
model.add(Dense(units=128, activation='relu', input_shape=(X_train_scaled.shape[1],)))

# hidden layer
model.add(Dense(units=64, activation='relu'))

# hidden layer
model.add(Dense(units=32, activation='relu'))

# output layer
model.add(Dense(units=1))

# Increase the learning rate slightly to 0.01 and allow up to 300 epochs so it reaches its full potential
# Use Huber loss[Huber loss acts like MSE for normal errors, but stops extreme luxury mansions from skewing the model] instead of mean_squared_error
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.01), loss='Huber', metrics=['mae'])

# EarlyStopping-> Without it, if you set epochs=150, your neural network might reach its peak accuracy at Epoch 45 and spend the next 105 epochs memorizing the training data (overfitting)
# monitor='val_loss' (What to watch)
# patience=10 (How long to wait) -> • ells Keras: "Don't panic on a single bad epoch. Wait until the validation loss fails to set a new record low for 10 consecutive epochs before pulling the brake."
# restore_best_weights=True (Rewinding to the peak): Because the model waited 10 extra epochs to be sure it wasn't improving anymore, its current state at the moment it stops is 10 epochs past its best performance. Setting this to True automatically rewinds the network's internal math weights back to the exact epoch where val_loss was at its absolute lowest.
early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

model.fit(
    X_train_scaled, y_train,
    validation_data = (X_test_scaled, y_test),
    epochs=150,
    batch_size=32,
    callbacks=[early_stop]
)

loss, mae = model.evaluate(X_test_scaled, y_test)
print(f"\nAverage Prediction Error (MAE) on Unseen Houses: {mae:,.2f}")

sample_house = X_test.iloc[[0]]
sample_house_scaled = scaler.transform(sample_house)

predicted_price = model.predict(sample_house_scaled)

print(f"Actual Price:    {y_test.iloc[0]:,.2f}")
print(f"Predicted Price: {predicted_price[0][0]:,.2f}")

model.save('Output/house_price_model.keras')

joblib.dump(scaler, 'Output/scaler.pkl')

print("\nModel and scaler saved succesfuly!")