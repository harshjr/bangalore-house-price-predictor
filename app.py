# ==========================================
# 🏡 Dynamic Real Estate Price Prediction Dashboard
# ==========================================
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px

# -------------------------------
# Load model and dataset
# -------------------------------
model = joblib.load("real_estate_model/best_model.joblib")
df = pd.read_csv("Bengaluru_House_Data.csv")

# Clean dataset minimally
df = df[['location', 'size', 'total_sqft', 'bath', 'price']].dropna()
df['bhk'] = df['size'].apply(lambda x: int(str(x).split()[0]) if str(x).split()[0].isdigit() else np.nan)
df['total_sqft'] = df['total_sqft'].apply(
    lambda x: float(x.split('-')[0]) if '-' in str(x) else pd.to_numeric(x, errors='coerce')
)
df = df.dropna(subset=['total_sqft', 'bhk', 'bath', 'price'])
df['price_per_sqft'] = df['price'] / df['total_sqft']

# -------------------------------
# Sidebar Inputs
# -------------------------------
st.sidebar.header("🔧 Enter Property Details")

locations = sorted(df['location'].dropna().unique().tolist())
location = st.sidebar.selectbox("📍 Location", locations)
bhk = st.sidebar.slider("🛏️ Bedrooms (BHK)", 1, int(df['bhk'].max()), 2)
bath = st.sidebar.slider("🚿 Bathrooms", 1, int(df['bath'].max()), 2)
total_sqft = st.sidebar.number_input("📐 Total Area (sqft)", value=1000.0, step=50.0)

if st.sidebar.button("Predict Price 💰"):
    input_data = pd.DataFrame([[location, total_sqft, bath, bhk]],
                              columns=['location_clean', 'total_sqft_num', 'bath', 'bhk'])
    try:
        predicted_price = model.predict(input_data)[0]
        st.session_state["prediction"] = predicted_price
    except Exception as e:
        st.error(f"Prediction failed: {e}")

# -------------------------------
# Layout: Header + Prediction Card
# -------------------------------
st.title("🏠 Bengaluru Real Estate Price Dashboard")

if "prediction" in st.session_state:
    pred = st.session_state["prediction"]
    st.markdown(f"""
        <div style="background-color:#f0f2f6;padding:20px;border-radius:10px;margin-bottom:20px;">
            <h3>💸 Predicted Price: <span style="color:#007BFF;">{pred:.2f}</span></h3>
            <p>Based on your inputs — <b>{bhk} BHK, {bath} Bath</b>, {total_sqft:.0f} sqft in <b>{location}</b>.</p>
        </div>
    """, unsafe_allow_html=True)

# -------------------------------
# Contextual Insights Section
# -------------------------------
st.subheader("📊 Market Insights for Selected Location")

# Filter data for selected location
loc_df = df[df['location'] == location]
if len(loc_df) < 5:
    st.warning("Not enough data for this location. Try another area.")
else:
    # 1️⃣ Compare user's price vs local average
    avg_loc_price = loc_df['price'].mean()
    avg_loc_sqft = loc_df['total_sqft'].mean()
    avg_price_per_sqft = avg_loc_price / avg_loc_sqft

    if "prediction" in st.session_state:
        diff = ((pred - avg_loc_price) / avg_loc_price) * 100
        trend = "higher" if diff > 0 else "lower"
        st.info(f"Your predicted price is **{abs(diff):.1f}% {trend}** than the average for this area.")

    # 2️⃣ Plot: Price vs Sqft (scatter for selected location)
    st.markdown("#### 📈 Price vs Area (sqft)")
    fig1 = px.scatter(
        loc_df, x='total_sqft', y='price', color='bhk',
        title=f"Property Prices in {location}",
        hover_data=['bath', 'bhk']
    )
    st.plotly_chart(fig1, use_container_width=True)

    # 3️⃣ BHK-wise average price in that area
    st.markdown("#### 🏘️ Average Price by BHK in this Area")
    bhk_avg = loc_df.groupby('bhk')['price'].mean().reset_index()
    fig2 = px.bar(
        bhk_avg, x='bhk', y='price',
        text='price', color='price', color_continuous_scale='Blues'
    )
    fig2.update_traces(texttemplate='%.2f', textposition='outside')
    st.plotly_chart(fig2, use_container_width=True)

    # 4️⃣ Price per sqft distribution
    st.markdown("#### 💹 Price per Sqft Distribution")
    fig3 = px.histogram(
        loc_df, x='price_per_sqft', nbins=30,
        title=f"Price per Sqft Distribution in {location}",
        color_discrete_sequence=['#00CC96']
    )
    st.plotly_chart(fig3, use_container_width=True)

# -------------------------------
# Optional: Overall Trends
# -------------------------------
with st.expander("📍 See Overall Bengaluru Market Trends"):
    avg_bhk_price = df.groupby('bhk')['price'].mean().reset_index()
    fig_all = px.line(avg_bhk_price, x='bhk', y='price', markers=True,
                      title="Average Price by BHK Across Bengaluru")
    st.plotly_chart(fig_all, use_container_width=True)