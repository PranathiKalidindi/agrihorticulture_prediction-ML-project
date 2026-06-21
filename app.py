import streamlit as st
import pandas as pd
import joblib
from datetime import datetime

# =============================
# STEP 1: Load cleaned dataset
# =============================
df = pd.read_csv("cleaned_agri_prices.csv")
df.columns = df.columns.str.lower()

# =============================
# STEP 2: Load trained ML models
# =============================
models = joblib.load("commodity_models.pkl")

# =============================
# STEP 3: App Title & Description
# =============================
st.title("🌾 Agri Commodity Price Prediction System")
st.write("Decision Support Tool for Government Buffer Stock Management")

# =============================
# STEP 4: Select Commodity
# =============================
commodity_list = sorted(df['commodity'].unique())
commodity = st.selectbox("Select Commodity", commodity_list)

# =============================
# STEP 5: Get current month & year
# =============================
today = datetime.today()
month = today.month
year = today.year

# =============================
# STEP 6: Predict price using ML
# =============================
model = models[commodity]          # select model for commodity
predicted_price = model.predict([[month, year]])[0]

# =============================
# STEP 7: Historical price analysis
# =============================
commodity_data = df[df['commodity'] == commodity]
average_price = commodity_data['modal_price'].mean()

# =============================
# STEP 8: Button → Decision Logic
# =============================
if st.button("Get Buffer Stock Decision"):

    # Show prices
    st.metric("📊 Historical Average Price", f"₹{round(average_price,2)}")
    st.metric("🤖 Predicted Price (Today)", f"₹{round(predicted_price,2)}")

    # Decision rules
    if predicted_price > average_price * 1.2:
        st.success("✅ Release Buffer Stock")
        st.write("Reason: Prices are higher than normal → control inflation")

    elif predicted_price < average_price * 0.8:
        st.warning("🟡 Procure & Store Buffer Stock")
        st.write("Reason: Prices are too low → protect farmers")

    else:
        st.info("ℹ️ Hold Buffer Stock")
        st.write("Reason: Market prices are stable")

    # =============================
    # STEP 9: Price Trend Visualization
    # =============================
    
    # =============================
    # STEP 10: Confidence Note
    # =============================
    st.caption("⚠️ Predictions are based on historical seasonality trends.")

st.subheader("📈 Historical Price Trend")

# Sort by date
commodity_data_sorted = commodity_data.sort_values("arrival_date")

# Line chart
st.line_chart(
    commodity_data_sorted.set_index("arrival_date")["modal_price"]
)
