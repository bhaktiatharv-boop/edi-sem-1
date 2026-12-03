# Milestone 2: Train forecasting model`r`n
import sqlite3
from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import LabelEncoder

DB_PATH = Path("parking.db")
MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "parking_model.pkl"

def train_model():
    if not DB_PATH.exists():
        raise FileNotFoundError("parking.db not found. Run src/db_setup.py first.")

    # 1. Load sensor readings from SQLite
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql("SELECT * FROM sensor_readings", conn)
    conn.close()

    df["LastUpdated"] = pd.to_datetime(df["LastUpdated"])
    df = df.sort_values(["SystemCodeNumber", "LastUpdated"]).reset_index(drop=True)

    # 2. Time-based features
    df["hour"] = df["LastUpdated"].dt.hour
    df["minute"] = df["LastUpdated"].dt.minute
    df["day_of_week"] = df["LastUpdated"].dt.dayofweek
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    # 3. Encode parking lot IDs as numbers
    encoder = LabelEncoder()
    df["lot_encoded"] = encoder.fit_transform(df["SystemCodeNumber"])

    # 4. Lag & Target features (Birmingham sensors log roughly every 30 mins)
    df["prev_occupancy_rate"] = df.groupby("SystemCodeNumber")["OccupancyRate"].shift(1)
    df["target_occupancy_30m"] = df.groupby("SystemCodeNumber")["OccupancyRate"].shift(-1)

    # Drop rows with missing lag/target values at day boundaries
    df = df.dropna(subset=["prev_occupancy_rate", "target_occupancy_30m"]).reset_index(drop=True)

    features = [
        "lot_encoded",
        "Capacity",
        "OccupancyRate",
        "prev_occupancy_rate",
        "hour",
        "minute",
        "day_of_week",
        "is_weekend",
    ]
    target = "target_occupancy_30m"

    # 5. Chronological 80/20 split (first 80% of timestamps for training, last 20% for testing)
    cutoff_time = df["LastUpdated"].quantile(0.8)
    train_df = df[df["LastUpdated"] <= cutoff_time]
    test_df = df[df["LastUpdated"] > cutoff_time]

    X_train, y_train = train_df[features], train_df[target]
    X_test, y_test = test_df[features], test_df[target]

    # 6. Train Random Forest Regressor
    print("Training Random Forest forecasting model...")
    model = RandomForestRegressor(n_estimators=100, max_depth=12, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)

    # 7. Evaluate accuracy
    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)

    print(f"Model Evaluation on Future Test Data:")
    print(f"  Mean Absolute Error (MAE): {mae * 100:.2f}% occupancy error")
    print(f"  R² Score: {r2:.4f}")

    # 8. Save model + encoder + feature list together
    MODEL_DIR.mkdir(exist_ok=True)
    artifact = {
        "model": model,
        "encoder": encoder,
        "features": features,
    }
    joblib.dump(artifact, MODEL_PATH)
    print(f"Saved model artifact to {MODEL_PATH}")

if __name__ == "__main__":
    train_model()