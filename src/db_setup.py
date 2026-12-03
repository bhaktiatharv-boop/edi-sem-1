# Milestone 1: Load CSV into SQLite`r`n
import sqlite3
import pandas as pd
from pathlib import Path

DB_PATH = Path("parking.db")
CSV_PATH = Path("data/dataset.csv")

def init_database():
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"Place dataset.csv inside {CSV_PATH.parent}/ first.")

    df = pd.read_csv(CSV_PATH)
    df["LastUpdated"] = pd.to_datetime(df["LastUpdated"])
    df["OccupancyRate"] = (df["Occupancy"] / df["Capacity"]).clip(0, 1)

    conn = sqlite3.connect(DB_PATH)

    # 1. Sensor readings table
    df.to_sql("sensor_readings", conn, if_exists="replace", index=False)

    # 2. Static lot metadata table (with placeholder Birmingham coordinates for map pins)
    lots = df[["SystemCodeNumber", "Capacity"]].drop_duplicates().reset_index(drop=True)
    lots["Latitude"] = 52.4862 + (lots.index * 0.0025) - 0.03
    lots["Longitude"] = -1.8904 + ((lots.index % 5) * 0.004) - 0.008
    lots.to_sql("parking_lots", conn, if_exists="replace", index=False)

    # 3. Empty table to log user searches & CO2 savings
    conn.execute("""
        CREATE TABLE IF NOT EXISTS prediction_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            searched_at TEXT,
            recommended_lot TEXT,
            arrival_mins INTEGER,
            predicted_occupancy REAL,
            co2_saved_kg REAL
        )
    """)

    conn.commit()
    conn.close()
    print(f"Success! Loaded {len(df)} rows across {len(lots)} parking lots into {DB_PATH}.")

if __name__ == "__main__":
    init_database()