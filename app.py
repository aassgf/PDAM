import streamlit as st
import pandas as pd
import numpy as np
import joblib
from tensorflow.keras.models import load_model
import matplotlib.pyplot as plt

# ==============================
# CONFIG
# ==============================
st.set_page_config(
    page_title="Prediksi Kebutuhan Air",
    layout="wide"
)

# ==============================
# LOAD MODEL
# ==============================
@st.cache_resource
def load_assets():
    model = load_model('lstm_model.h5')
    scaler = joblib.load('scaler.pkl')
    return model, scaler

model, scaler = load_assets()

time_steps = 3
features = ['konsumsi_air', 'jumlah_pelanggan', 'libur', 'day_of_week']
n_features = len(features)

# ==============================
# TITLE
# ==============================
st.title("💧 Prediksi Kebutuhan Air (LSTM)")
st.write("Menggunakan model LSTM untuk prediksi harian")

# ==============================
# LOAD DATA
# ==============================
df = pd.read_excel('data_test.xlsx')
df['tanggal'] = pd.to_datetime(df['tanggal'])
df = df.sort_values('tanggal')

df['day_of_week'] = df['tanggal'].dt.dayofweek

# ==============================
# SIDEBAR
# ==============================
st.sidebar.header("Pengaturan")

days = st.sidebar.slider("Jumlah hari prediksi", 1, 30, 7)

# ==============================
# FUNCTION PREDICT
# ==============================
def predict_future(data_scaled, n_days):
    predictions = []
    current_input = data_scaled[-time_steps:].copy()

    for _ in range(n_days):
        x = current_input.reshape((1, time_steps, n_features))
        pred = model.predict(x, verbose=0)

        predictions.append(pred[0,0])

        new_row = current_input[-1].copy()
        new_row[0] = pred[0,0]

        current_input = np.vstack((current_input[1:], new_row))

    dummy = np.zeros((len(predictions), n_features))
    dummy[:,0] = predictions

    result = scaler.inverse_transform(dummy)[:,0]
    return result

# ==============================
# PREPROCESS
# ==============================
data = df[features].values
data_scaled = scaler.transform(data)

# ==============================
# BUTTON
# ==============================
if st.button("🚀 Jalankan Prediksi"):
    
    preds = predict_future(data_scaled, days)

    # ==============================
    # METRIC
    # ==============================
    st.metric("Prediksi Besok", round(preds[0],2))

    # ==============================
    # TABEL
    # ==============================
    future_dates = pd.date_range(
        start=df['tanggal'].iloc[-1] + pd.Timedelta(days=1),
        periods=days
    )

    result_df = pd.DataFrame({
        "Tanggal": future_dates,
        "Prediksi": preds
    })

    st.subheader("📊 Hasil Prediksi")
    st.dataframe(result_df)

    # ==============================
    # PLOT HISTORIS + PREDIKSI
    # ==============================
    st.subheader("📈 Grafik Prediksi")

    fig, ax = plt.subplots(figsize=(10,5))

    # historis
    ax.plot(df['tanggal'], df['konsumsi_air'], label='Actual')

    # prediksi
    ax.plot(future_dates, preds, marker='o', linestyle='--', label='Forecast')

    ax.legend()
    ax.set_title("Actual vs Prediksi")

    st.pyplot(fig)