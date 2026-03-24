# =========================
# Real Estate Price Prediction - Training Script
# =========================
import pandas as pd
import numpy as np
import joblib, os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import warnings
warnings.filterwarnings("ignore")

# ---- LOAD DATA ----
df = pd.read_csv("Bengaluru_House_Data.csv")
print("Loaded data:", df.shape)

# ---- BASIC CLEANING ----
data = df[['location', 'size', 'total_sqft', 'bath', 'price']].dropna()

# Extract BHK count from "size" column
def extract_bhk(x):
    try:
        return int(str(x).split()[0])
    except:
        return None

data['bhk'] = data['size'].apply(extract_bhk)
data = data.dropna(subset=['bhk'])
data['bhk'] = data['bhk'].astype(int)

# Convert total_sqft (handle ranges and text)
def parse_total_sqft(x):
    try:
        if '-' in str(x):
            a, b = str(x).split('-')
            return (float(a.strip()) + float(b.strip())) / 2
        return float(x)
    except:
        import re
        nums = re.findall(r"[\d\.]+", str(x))
        return float(nums[0]) if nums else np.nan

data['total_sqft_num'] = data['total_sqft'].apply(parse_total_sqft)
data = data.dropna(subset=['total_sqft_num'])

# Filter unrealistic values
data['sqft_per_bhk'] = data['total_sqft_num'] / data['bhk']
data = data[(data['sqft_per_bhk'] >= 150) & (data['sqft_per_bhk'] <= 10000)]

# Simplify location
data['location'] = data['location'].str.strip()
loc_counts = data['location'].value_counts()
data['location_clean'] = data['location'].apply(
    lambda x: x if loc_counts.get(x, 0) > 10 else 'other'
)

# ---- FINAL DATASET ----
final = data[['location_clean', 'total_sqft_num', 'bath', 'bhk', 'price']].dropna()
X = final[['location_clean', 'total_sqft_num', 'bath', 'bhk']]
y = final['price']

# ---- TRAIN/TEST SPLIT ----
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---- PREPROCESSING PIPELINE ----
numeric_features = ['total_sqft_num', 'bath', 'bhk']
categorical_features = ['location_clean']

preprocessor = ColumnTransformer([
    ('num', StandardScaler(), numeric_features),
    ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_features)
])

# ---- MODELS ----
models = {
    "Linear Regression": Pipeline([
        ('pre', preprocessor),
        ('model', LinearRegression())
    ]),
    "Random Forest": Pipeline([
        ('pre', preprocessor),
        ('model', RandomForestRegressor(
            n_estimators=40, random_state=42, max_depth=12))
    ]),
    "Gradient Boosting": Pipeline([
        ('pre', preprocessor),
        ('model', GradientBoostingRegressor(
            n_estimators=50, random_state=42, max_depth=5))
    ])
}

# ---- TRAIN AND EVALUATE ----
results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    rmse = mean_squared_error(y_test, preds, squared=False)
    r2 = r2_score(y_test, preds)
    mae = mean_absolute_error(y_test, preds)
    results[name] = {'RMSE': rmse, 'R2': r2, 'MAE': mae}
    print(f"{name}: RMSE={rmse:.2f}, R2={r2:.3f}, MAE={mae:.2f}")

best_model_name = min(results, key=lambda k: results[k]['RMSE'])
best_model = models[best_model_name]
print("\n✅ Best model:", best_model_name, results[best_model_name])

# ---- SAVE MODEL ----
os.makedirs("real_estate_model", exist_ok=True)
joblib.dump(best_model, "real_estate_model/best_model.joblib")
joblib.dump(preprocessor, "real_estate_model/preprocessor.joblib")
print("💾 Saved model and preprocessor in /real_estate_model")

# ---- SAMPLE PREDICTIONS ----
sample = X_test.iloc[:5].copy()
sample["predicted_price"] = best_model.predict(sample)
print("\nSample predictions:")
print(sample)
