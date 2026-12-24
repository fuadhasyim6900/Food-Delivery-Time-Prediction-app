from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

import theme as ui

BASE = Path(__file__).parent / "Models"
CODE_URL = "https://github.com/fuadhasyim6900/Food-Delivery-Time-Prediction-app"
TRAFFIC = {"Low": 1.0, "Medium": 1.3, "High": 1.6}
TYPICAL_ERROR = 6.4  # mean absolute error on the test data, in minutes

ui.setup("Food Delivery Time", "🛵")


@st.cache_resource(show_spinner="Loading model...")
def load_artifacts():
    names = ["xgb_model", "encoder", "num_cols", "cat_cols", "feature_order"]
    return [joblib.load(BASE / f"{name}.pkl") for name in names]


model, encoder, num_cols, cat_cols, feature_order = load_artifacts()


def predict(order):
    """Rebuild the training features for one order and return the minutes."""
    df = pd.DataFrame([order])
    df["Distance_Category"] = pd.cut(
        df["Distance_km"], bins=[0, 3, 7, 12, 20], labels=["Very_Near", "Near", "Medium", "Far"]
    )
    df["Experience_Level"] = pd.cut(
        df["Courier_Experience_yrs"], bins=[-1, 2, 5, 10], labels=["Junior", "Mid", "Senior"]
    )
    df["Is_Peak_Hour"] = df["Time_of_Day"].isin(["Morning", "Evening"]).astype(int)
    df["Distance_x_Traffic"] = df["Distance_km"] * df["Traffic_Level"].map(TRAFFIC)
    df["Prep_x_Peak"] = df["Preparation_Time_min"] * df["Is_Peak_Hour"]
    encoded = pd.DataFrame(encoder.transform(df[cat_cols]), columns=encoder.get_feature_names_out(cat_cols))
    row = pd.concat([df[num_cols], encoded], axis=1).reindex(columns=feature_order, fill_value=0)
    return float(model.predict(row)[0])


ui.hero(
    "Food Delivery Time Prediction",
    "Enter the order details to estimate how long the delivery will take.",
    [("1,000", "past deliveries in the dataset"), ("About 6 min", "typical prediction error"), ("XGBoost", "tuned regression model")],
)

left, right = st.columns([1.75, 1], gap="medium")

with left:
    with ui.card("order"):
        ui.section("Order")
        a, b = st.columns(2, gap="medium")
        distance = a.slider("Distance (km)", 0.6, 20.0, 5.0, 0.1, format="%.1f")
        prep = b.slider("Preparation time (minutes)", 5, 29, 15)

    with ui.card("conditions"):
        ui.section("Conditions")
        a, b = st.columns(2, gap="medium")
        traffic = a.radio("Traffic", list(TRAFFIC), horizontal=True)
        weather = b.selectbox("Weather", ["Clear", "Rainy", "Foggy", "Windy", "Snowy"])
        time_of_day = a.selectbox("Time of day", ["Morning", "Afternoon", "Evening", "Night"])

    with ui.card("courier"):
        ui.section("Courier")
        a, b = st.columns(2, gap="medium")
        vehicle = a.radio("Vehicle", ["Bike", "Scooter", "Car"], horizontal=True)
        experience = b.slider("Experience (years)", 0, 9, 2)

order = {
    "Distance_km": distance, "Weather": weather, "Traffic_Level": traffic, "Time_of_Day": time_of_day,
    "Vehicle_Type": vehicle, "Preparation_Time_min": prep, "Courier_Experience_yrs": float(experience),
}

with right, ui.card("result"):
    ui.section("Estimated delivery time")
    minutes = predict(order)
    ui.result("ok", f"{minutes:.0f} minutes",
              f"Usually between {max(minutes - TYPICAL_ERROR, 0):.0f} and {minutes + TYPICAL_ERROR:.0f} minutes.")
    ui.html('<p class="sec" style="margin:18px 0 0">Same order, other traffic</p>')
    levels = {level: predict({**order, "Traffic_Level": level}) for level in TRAFFIC}
    longest = max(levels.values())
    ui.html("".join(
        f'<div class="score" style="margin-top:12px"><span>{level}</span><span>{value:.0f} min</span></div>'
        f'<div class="bar"><i style="width:{value / longest * 100:.0f}%;'
        f'background:{ui.RED if level == traffic else ui.GREY}"></i></div>'
        for level, value in levels.items()
    ))
    ui.note("The range uses the model's average error on test data. Single deliveries can take longer. Portfolio demo.")

ui.footer(CODE_URL)
