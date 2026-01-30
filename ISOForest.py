import pandas as pd
from sklearn.ensemble import IsolationForest
import joblib

print("Loading data...")
df = pd.read_csv("training_data.csv")

print("Training Isolation Forest...")
model = IsolationForest(
    n_estimators=100,
    contamination=0.02,
    random_state=42,
    n_jobs=-1
)

model.fit(df)

joblib.dump(model, "iforest_model.joblib")

print("Training complete. Model saved.")
