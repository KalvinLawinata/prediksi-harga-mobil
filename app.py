import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
from datetime import datetime

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Prediksi Harga Mobil",
    page_icon="🚗",
    layout="wide",
)

# ── Load model & metadata ──────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    return joblib.load("xgboost_best.joblib")

@st.cache_resource
def load_preprocessor():
    return joblib.load("preprocessor.joblib")

@st.cache_data
def load_meta():
    with open("model_meta.json") as f:
        return json.load(f)

model       = load_model()
preprocessor = load_preprocessor()
meta        = load_meta()

# ── Styling ────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2.4rem;
        font-weight: 800;
        color: #1a1a2e;
        text-align: center;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .result-box {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        border-radius: 16px;
        padding: 2rem;
        color: white;
        text-align: center;
        margin: 1rem 0;
    }
    .result-price {
        font-size: 3rem;
        font-weight: 800;
        letter-spacing: -1px;
    }
    .result-label {
        font-size: 1rem;
        opacity: 0.9;
        margin-bottom: 0.3rem;
    }
    .result-sub {
        font-size: 1.2rem;
        opacity: 0.85;
        margin-top: 0.5rem;
    }
    div[data-testid="stSidebar"] {
        background-color: #f8f9ff;
    }
</style>
""", unsafe_allow_html=True)

# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown('<p class="main-header">🚗 Prediksi Harga Mobil</p>', unsafe_allow_html=True)
st.markdown(
    f'<p class="sub-header">Powered by XGBoost · R² = {meta["metrics"]["r2"]:.4f}</p>',
    unsafe_allow_html=True
)

# ── Sidebar ─────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("📊 Performa Model")
    st.metric("R² Score", f"{meta['metrics']['r2']:.4f}")
    st.metric("MAE",       f"£{meta['metrics']['mae']:,.2f}")
    st.metric("RMSE",      f"£{meta['metrics']['rmse']:,.2f}")
    st.markdown("---")
    st.header("ℹ️ Info Model")
    st.info(
        "Model: **XGBoost Regressor**\n\n"
        "- `n_estimators` = 200\n"
        "- `max_depth` = 9\n"
        "- `learning_rate` = 0.2\n"
        "- Preprocessing: StandardScaler + OneHotEncoder"
    )
    st.markdown("---")
    st.caption("Tugas Akhir · Prediksi Harga Kendaraan")

# ── Input Form ─────────────────────────────────────────────────────────────────
st.markdown("### 🔧 Masukkan Spesifikasi Kendaraan")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("**Informasi Dasar**")
    model_car = st.selectbox(
        "Model Kendaraan",
        options=meta["model_options"],
        help="Pilih model kendaraan"
    )
    year = st.slider(
        "Tahun Produksi",
        min_value=1990,
        max_value=datetime.now().year,
        value=2018,
        step=1
    )
    transmission = st.selectbox(
        "Transmisi",
        options=meta["transmission_options"]
    )

with col2:
    st.markdown("**Detail Teknis**")
    mileage = st.number_input(
        "Jarak Tempuh (miles)",
        min_value=0,
        max_value=500_000,
        value=30_000,
        step=1_000
    )
    engine_size = st.number_input(
        "Ukuran Mesin (L)",
        min_value=0.5,
        max_value=8.0,
        value=2.0,
        step=0.1,
        format="%.1f"
    )
    fuel_type = st.selectbox(
        "Jenis Bahan Bakar",
        options=meta["fueltype_options"]
    )

with col3:
    st.markdown("**Efisiensi & Pajak**")
    mpg = st.number_input(
        "Konsumsi BBM (MPG)",
        min_value=5.0,
        max_value=200.0,
        value=50.0,
        step=1.0,
        format="%.1f"
    )
    tax = st.number_input(
        "Pajak Tahunan (£)",
        min_value=0,
        max_value=600,
        value=150,
        step=10
    )

# ── Feature Engineering ────────────────────────────────────────────────────────
car_age          = datetime.now().year - year
efficiency_index = mpg / engine_size if engine_size > 0 else 0.0
mileage_per_year = mileage / car_age  if car_age > 0   else float(mileage)

# ── Preview fitur turunan ──────────────────────────────────────────────────────
with st.expander("🔍 Lihat Fitur Turunan (Feature Engineering)"):
    c1, c2, c3 = st.columns(3)
    c1.metric("Car Age",          f"{car_age} tahun")
    c2.metric("Efficiency Index", f"{efficiency_index:.2f} mpg/L")
    c3.metric("Mileage / Year",   f"{mileage_per_year:,.0f} miles/tahun")

# ── Predict ────────────────────────────────────────────────────────────────────
st.markdown("---")
predict_btn = st.button("🔮 Prediksi Harga Sekarang", type="primary", use_container_width=True)

if predict_btn:
    input_df = pd.DataFrame([{
        "model":            model_car,
        "transmission":     transmission,
        "fuelType":         fuel_type,
        "mileage":          mileage,
        "tax":              tax,
        "mpg":              mpg,
        "engineSize":       engine_size,
        "car_age":          car_age,
        "efficiency_index": efficiency_index,
        "mileage_per_year": mileage_per_year,
    }])

    prediction = float(model.predict(input_df)[0])
    prediction = max(0, prediction)

    st.markdown(f"""
    <div class="result-box">
        <div class="result-label">💰 Estimasi Harga Kendaraan</div>
        <div class="result-price">£{prediction:,.0f}</div>
        <div class="result-sub">≈ Rp {prediction * 20_000:,.0f}</div>
    </div>
    """, unsafe_allow_html=True)

    # Confidence range ±MAE
    mae  = meta["metrics"]["mae"]
    low  = max(0, prediction - mae)
    high = prediction + mae
    st.info(f"📏 **Rentang Estimasi (±MAE):** £{low:,.0f}  –  £{high:,.0f}")

    # Ringkasan input
    with st.expander("📋 Ringkasan Input"):
        summary = {
            "Model":             model_car,
            "Tahun":             year,
            "Transmisi":         transmission,
            "Bahan Bakar":       fuel_type,
            "Jarak Tempuh":      f"{mileage:,} miles",
            "Ukuran Mesin":      f"{engine_size} L",
            "MPG":               mpg,
            "Pajak Tahunan":     f"£{tax}",
            "Car Age":           f"{car_age} tahun",
            "Efficiency Index":  f"{efficiency_index:.2f}",
            "Mileage / Year":    f"{mileage_per_year:,.0f}",
        }
        st.table(pd.DataFrame(summary.items(), columns=["Fitur", "Nilai"]))