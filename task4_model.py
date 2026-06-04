import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# 1. Load data
train_df = pd.read_csv('train.csv')
features = ['OverallQual', 'GrLivArea', 'GarageCars', 'TotalBsmtSF']
X = train_df[features].fillna(0)
y = train_df['SalePrice']

# 2. Train model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# 3. Save Model Metrics to a text file
r2 = r2_score(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

with open('model_metrics.txt', 'w') as f:
    f.write(f"Model: Linear Regression\n")
    f.write(f"R-squared Score: {r2:.2f}\n")
    f.write(f"RMSE: {rmse:.2f}\n")

# 4. Save Plot to a PNG file
plt.figure(figsize=(10, 6))
plt.scatter(y_test, y_pred, alpha=0.5, color='blue')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.xlabel('Actual Prices')
plt.ylabel('Predicted Prices')
plt.title('Actual vs Predicted SalePrice')
plt.savefig('actual_vs_predicted.png')
plt.show()

print("Files generated successfully!")