# Objective I: Linear Regression on California Housing Data

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Load dataset
california = fetch_california_housing(as_frame=True)
X = california.data
y = california.target

print("Dataset Shape:", X.shape)
print("Feature Names:", california.feature_names)
print("Target Variable: MedHouseVal")

# Quick EDA
sns.histplot(y, kde=True, color='skyblue')
plt.title("Distribution of Median House Value")
plt.xlabel("Median House Value")
plt.show()

# 2. Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Fit Linear Regression Model
model = LinearRegression()
model.fit(X_train, y_train)

# 4. Evaluate Model
y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel Performance:")
print(f"Mean Absolute Error: {mae:.3f}")
print(f"Mean Squared Error: {mse:.3f}")
print(f"R² Score: {r2:.3f}")

# 5. Visualization
plt.figure(figsize=(6, 6))
sns.scatterplot(x=y_test, y=y_pred, alpha=0.6)
plt.xlabel("True Values (y_test)")
plt.ylabel("Predicted Values (y_pred)")
plt.title("True vs Predicted Median House Value")
plt.show()
