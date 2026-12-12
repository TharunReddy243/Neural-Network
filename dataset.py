import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Handle Dataset
# 1. Check columns
# 2. Check Data types
# 3. Handle Missing values
# 4. Convert Text Columns to Numbers (ex: Binary text (Yes/No): Map them directly: df_clean['furnished'] = df_clean['furnished'].map({'Yes': 1, 'No': 0}).)
# 5. Split into Training and Testing Sets
# 6. Scale Your Features (StandardScaler) (Squish all input columns onto the same scale so large numbers (like sqft) don't overpower small numbers (like bedrooms))



df = pd.read_csv('Training-data/housing.csv')

print("Columns: ", df.columns.tolist()) # Print a list of all column names

print(df.head()) # Preview the first 5 rows to see what the data looks like

print(df.info()) # Check data types (numbers vs. text) and count missing values

print(df['Renovation Year'].value_counts())

wanted_features = ['number of bedrooms', # Pick only the columns you want
    'number of bathrooms',
    'living area',
    'lot area',
    'number of floors']

df_clean = df[wanted_features+ ['Price']].copy() # Filter the DataFrame to keep only those columns
 
print(df_clean.isnull().sum()) # Check missing values

df_clean = df_clean.dropna() # removes any row with a blank cell

df_clean['furnished'] = df_clean['furnished'].map({'Yes': 1, 'No': 0}) # Binary text (Yes/No)

# Split into Training and Testing Sets

X = df_clean.drop(columns=['Price'])
y = df_clean['Price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42) # 80% for training, 20% for testing

# Scale Your Features

scaler = StandardScaler()

# Fit ONLY on training data, then transform both train and test sets
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# One hot encoding

# Suppose your location column has three neighborhoods: Hyderabad, Bengaluru, and Mumbai.
# If you replace them with 1, 2, and 3, the neural network will do math on those numbers.
# It will mistakenly think Mumbai (3) is "3 times bigger" than Hyderabad (1), or that Bengaluru (2) is the exact average of Hyderabad and Mumbai.
# Instead of one column with 1, 2, 3, pd.get_dummies() creates a brand-new column for each neighborhood and acts like a set of on/off switches (1 = Yes, 0 = No)
# Original location	location_Hyderabad	location_Bengaluru	location_Mumbai
# Hyderabad	1	0	0
# Bengaluru	0	1	0
# Mumbai	0	0	1

df_clean = pd.get_dummies(df_clean, columns=['location'], drop_first=True)

# drop_first=True: Drops the very first category column (e.g., location_Hyderabad) to avoid redundant data. If both location_Bengaluru and location_Mumbai are 0, the model automatically knows by elimination that the house must be in Hyderabad