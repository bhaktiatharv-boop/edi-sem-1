# Milestone 3: Streamlit dashboard`r`n
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

import folium
import joblib
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

DB_PATH = Path("parking.db")
MODEL_PATH = Path("models/parking_model.pkl")

st.set_page_config(page_title="SmartPark AI — Arrival Predictor", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_data():
    conn = sqlite3.connect(DB_PATH)
    readings = pd.read_sql("SELECT * FROM sensor_readings", conn)
    lots = pd.read_sql("SELECT * FROM parking_lots", conn)
    conn.close()
    readings["LastUpdated"] = pd.to_datetime(readings["LastUpdated"])
    readings = readings.sort_values(["SystemCodeNumber", "LastUpdated"]).reset_index(drop=True)
    return readings, lots


def forecast_for_timestamp(readings_df, lots_df, artifact, selected_time, arrival_mins):
    model = artifact["model"]
    encoder = artifact["encoder"]
    features = artifact["features"]

    # Get latest reading at or before selected_time for each lot
    past = readings_df[readings_df["LastUpdated"] <= selected_time].copy()
    latest = past.groupby("SystemCodeNumber").tail(2).copy()

    rows = []
    for lot_id, group in latest.groupby("SystemCodeNumber"):
        if lot_id not in encoder.classes_:
            continue
        curr_row = group.iloc[-1]
        prev_rate = group.iloc[-2]["OccupancyRate"] if len(group) > 1 else curr_row["OccupancyRate"]
        curr_rate = curr_row["OccupancyRate"]
        capacity = curr_row["Capacity"]

        # Iterative 30-min step forecasting up to arrival_mins
        steps = arrival_mins // 30
        pred_rate = curr_rate
        sim_prev = prev_rate
        sim_time = selected_time

        for _ in range(steps):
            X_step = pd.DataFrame([{
                "lot_encoded": encoder.transform([lot_id])[0],
                "Capacity": capacity,
                "OccupancyRate": pred_rate,
                "prev_occupancy_rate": sim_prev,
                "hour": sim_time.hour,
                "minute": sim_time.minute,
                "day_of_week": sim_time.day_of_week,
                "is_weekend": int(sim_time.day_of_week >= 5),
            }])[features]

            next_rate = float(model.predict(X_step)[0])
            next_rate = max(0.0, min(1.0, next_rate))
            sim_prev = pred_rate
            pred_rate = next_rate
            sim_time += timedelta(minutes=30)

        rows.append({
            "SystemCodeNumber": lot_id,
            "Capacity": int(capacity),
            "Current_Occupancy_%": round(curr_rate * 100, 1),
            "Predicted_Occupancy_%": round(pred_rate * 100, 1),
            "Predicted_Free_Spots": max(0, int(round(capacity * (1 - pred_rate)))),
        })

    result = pd.DataFrame(rows).merge(lots_df[["SystemCodeNumber", "Latitude", "Longitude"]], on="SystemCodeNumber")
    return result.sort_values("Predicted_Occupancy_%").reset_index(drop=True)


def log_prediction(recommended_lot, arrival_mins, pred_occ, co2_saved):
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        INSERT INTO prediction_logs (searched_at, recommended_lot, arrival_mins, predicted_occupancy, co2_saved_kg)
        VALUES (?, ?, ?, ?, ?)
        """,
        (datetime.now().isoformat(timespec="seconds"), recommended_lot, arrival_mins, pred_occ, co2_saved),
    )
    conn.commit()
    conn.close()


def get_total_co2_saved():
    conn = sqlite3.connect(DB_PATH)
    total = conn.execute("SELECT COALESCE(SUM(co2_saved_kg), 0) FROM prediction_logs").fetchone()[0]
    count = conn.execute("SELECT COUNT(*) FROM prediction_logs").fetchone()[0]
    conn.close()
    return round(total, 2), count


# --- UI LAYOUT ---
st.title("SmartPark AI: Arrival-Time Occupancy & Eco-Routing Predictor")
st.caption("Forecasts parking availability at your ETA—not just right now—to prevent cruising congestion and CO2 emissions.")

if not DB_PATH.exists() or not MODEL_PATH.exists():
    st.error("Missing parking.db or models/parking_model.pkl. Run db_setup.py and train.py first.")
    st.stop()

artifact = load_model()
readings_df, lots_df = load_data()

# Sidebar controls
st.sidebar.header("Trip Planner")
available_times = sorted(readings_df["LastUpdated"].dt.floor("30min").unique())
# Pick a default busy daytime slot
default_idx = min(len(available_times) - 1, max(0, len(available_times) // 2))
selected_time = st.sidebar.selectbox(
    "Current Time (Simulated Live Feed)",
    options=available_times,
    index=default_idx,
    format_func=lambda ts: pd.Timestamp(ts).strftime("%a, %d %b %Y — %I:%M %p"),
)

arrival_mins = st.sidebar.select_slider(
    "Minutes Until You Arrive (ETA)",
    options=[0, 30, 60, 90],
    value=30,
)

target_lot = st.sidebar.selectbox(
    "Your Intended Destination Lot",
    options=sorted(lots_df["SystemCodeNumber"].unique()),
)

# Run prediction
forecast_df = forecast_for_timestamp(readings_df, lots_df, artifact, pd.Timestamp(selected_time), arrival_mins)

if forecast_df.empty:
    st.warning("No sensor data available before this timestamp. Choose a later time.")
    st.stop()

intended_row = forecast_df[forecast_df["SystemCodeNumber"] == target_lot].iloc[0]
best_row = forecast_df.iloc[0]

# Smart rerouting & CO2 savings logic
needs_reroute = intended_row["Predicted_Occupancy_%"] >= 85.0 and best_row["SystemCodeNumber"] != target_lot
mins_saved = 8 if needs_reroute else 2
co2_saved = 0.32 if needs_reroute else 0.08

if st.sidebar.button("Save Route & Log Eco-Impact"):
    log_prediction(best_row["SystemCodeNumber"], arrival_mins, best_row["Predicted_Occupancy_%"], co2_saved)
    st.sidebar.success("Trip logged to SQLite!")

total_co2, total_trips = get_total_co2_saved()

# Top KPI Row
c1, c2, c3, c4 = st.columns(4)
c1.metric(
    f"{target_lot} at Arrival (+{arrival_mins}m)",
    f"{intended_row['Predicted_Occupancy_%']}% Full",
    delta=f"{round(intended_row['Predicted_Occupancy_%'] - intended_row['Current_Occupancy_%'], 1)}% vs now",
    delta_color="inverse",
)
c2.metric(
    "Recommended Best Lot",
    best_row["SystemCodeNumber"],
    delta=f"{best_row['Predicted_Free_Spots']} spots free at ETA",
)
c3.metric(
    "Est. Trip Savings",
    f"{mins_saved} mins | {co2_saved} kg CO2",
    delta="Rerouted away from congestion" if needs_reroute else "Direct optimal route",
)
c4.metric(
    "Cumulative Community CO2 Saved",
    f"{total_co2} kg",
    delta=f"Across {total_trips} logged trips",
)

if needs_reroute:
    st.warning(
        f"**Congestion Alert:** `{target_lot}` is currently {intended_row['Current_Occupancy_%']}% full, "
        f"but is predicted to reach **{intended_row['Predicted_Occupancy_%']}%** when you arrive in {arrival_mins} mins. "
        f"Reroute to **`{best_row['SystemCodeNumber']}`** ({best_row['Predicted_Occupancy_%']}% predicted) to save ~8 mins of cruising."
    )
else:
    st.success(
        f"**Good to Go:** `{target_lot}` is projected to be **{intended_row['Predicted_Occupancy_%']}%** full at your ETA "
        f"({intended_row['Predicted_Free_Spots']} spots available)."
    )

# Main Content: Interactive Map + Comparison Table
col_map, col_table = st.columns([1.3, 1])

with col_map:
    st.subheader(f"Predicted Lot Status at ETA (+{arrival_mins} mins)")
    m = folium.Map(location=[52.4862, -1.8904], zoom_start=13, tiles="CartoDB dark_matter")

    for _, row in forecast_df.iterrows():
        occ = row["Predicted_Occupancy_%"]
        color = "green" if occ < 65 else ("orange" if occ < 85 else "red")
        folium.CircleMarker(
            location=[row["Latitude"], row["Longitude"]],
            radius=9,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.85,
            popup=(
                f"<b>{row['SystemCodeNumber']}</b><br>"
                f"Now: {row['Current_Occupancy_%']}%<br>"
                f"At ETA (+{arrival_mins}m): {occ}%<br>"
                f"Est. Free Spots: {row['Predicted_Free_Spots']}"
            ),
        ).add_to(m)

    st_folium(m, width=650, height=430)

with col_table:
    st.subheader("All Lots Ranked by Arrival Availability")
    display_cols = ["SystemCodeNumber", "Current_Occupancy_%", "Predicted_Occupancy_%", "Predicted_Free_Spots"]
    st.dataframe(forecast_df[display_cols], use_container_width=True, height=430)