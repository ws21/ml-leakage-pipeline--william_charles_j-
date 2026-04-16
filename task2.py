import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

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
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)
print("MAE:", mae)
print("RMSE:", rmse)
print("R2:", r2)

# Explanation (important for exam/assessment)
# MAE tells the average absolute difference between actual and predicted values.
# RMSE penalizes larger errors more heavily, giving insight into prediction accuracy.
# R² indicates how well the model explains variance (closer to 1 means better fit).