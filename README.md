# SmartPark AI — Arrival-Time Parking Occupancy & Eco-Routing Predictor

An end-to-end machine learning web application that forecasts parking lot occupancy **30 to 90 minutes into the future** (at a driver's actual ETA) and recommends optimal parking alternatives to reduce cruising congestion and CO2 emissions.

## Key Features
- **Arrival-Time Forecasting:** Iterative 30-minute step prediction using a Random Forest Regressor trained on historical occupancy lag features and temporal patterns (**1.73% MAE**, **$R^2 = 0.9884$** on chronological test data).
- **Smart Eco-Routing:** Automatically alerts drivers when their target lot will exceed 85% capacity upon arrival and recommends nearby lower-occupancy lots based on a proximity-weighted score.
- **Interactive Geospatial Map:** Dynamic Folium map with color-coded status markers (Green/Orange/Red) that update in real time as you adjust your arrival window.
- **Persistent Impact Tracking:** Uses SQLite (`parking.db`) to store sensor logs, lot metadata, and cumulative community CO2 and time savings.

## Tech Stack
- **Machine Learning:** Python, Pandas, Scikit-Learn (`RandomForestRegressor`), Joblib
- **Database:** SQLite (`sqlite3`)
- **Frontend & Visualization:** Streamlit, Folium (`streamlit-folium`)

## How to Run Locally
1. Install dependencies:
   ```bash
   python -m pip install -r requirements.txt
