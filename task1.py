import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

np.random.seed(42)
n = 60
area_sqft = np.random.randint(500, 3000, n)
num_bedrooms = np.random.randint(1, 5, n)
age_years = np.random.randint(0, 30, n)
price_lakhs = (
    0.05 * area_sqft +
    5 * num_bedrooms -
    0.8 * age_years +
    np.random.normal(0, 10, n)
)
df = pd.DataFrame({
    'area_sqft': area_sqft,
    'num_bedrooms': num_bedrooms,
    'age_years': age_years,
    'price_lakhs': price_lakhs
})
X = df[['area_sqft', 'num_bedrooms', 'age_years']]
y = df['price_lakhs']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(X_train, y_train)
print("Intercept:", model.intercept_)
print("Coefficients:")
for feature, coef in zip(X.columns, model.coef_):
    print(f"{feature}: {coef}")
y_pred = model.predict(X_test)
results = pd.DataFrame({
    'Actual': y_test.values,
    'Predicted': y_pred
})
print("\nFirst 5 Actual vs Predicted values:")
print(results.head())