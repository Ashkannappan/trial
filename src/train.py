import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Create directories if they don't exist
os.makedirs('assets', exist_ok=True)
os.makedirs('models', exist_ok=True)

# 1. Load Dataset
data_path = 'data/Admission_Predict.csv'
if not os.path.exists(data_path):
    raise FileNotFoundError(f"Dataset not found at {data_path}. Please ensure it is placed correctly.")

data = pd.read_csv(data_path)

# 2. Explore Data
print("First five rows:")
print(data.head())
print("\nData info:")
print(data.info())
print("\nMissing values per column:")
print(data.isnull().sum())

# 3. Data Visualization
plt.figure(figsize=(10,6))
sns.heatmap(data.corr(), annot=True, cmap='coolwarm')
plt.title('Correlation Matrix')
plt.savefig('assets/correlation_matrix.png')
print("Saved correlation matrix to assets/correlation_matrix.png")

plt.figure(figsize=(6,4))
data['CGPA'].hist(bins=20)
plt.xlabel('CGPA')
plt.ylabel('Count')
plt.title('CGPA Distribution')
plt.savefig('assets/cgpa_histogram.png')
print("Saved CGPA histogram to assets/cgpa_histogram.png")

# 4. Prepare Features and Target
X = data.drop(['Chance of Admit ', 'Serial No.'], axis=1)
y = data['Chance of Admit ']

# 5. Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 6. Model Training
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 7. Model Evaluation
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f'Mean Squared Error: {mse:.4f}')
print(f'R2 Score: {r2:.4f}')

# 8. Feature Importance Visualization
features = X.columns
importances = model.feature_importances_
indices = np.argsort(importances)[::-1]

plt.figure(figsize=(8,6))
sns.barplot(x=importances[indices], y=features[indices])
plt.title('Feature Importances')
plt.tight_layout()
plt.savefig('assets/feature_importance.png')
print("Saved feature importance chart to assets/feature_importance.png")

# 9. Save Model for Future Use
joblib.dump(model, 'models/admission_model.pkl')
print("Model saved to models/admission_model.pkl")
