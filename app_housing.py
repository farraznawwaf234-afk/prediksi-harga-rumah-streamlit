import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ============================================================
# Bagian 1 - Konfigurasi halaman (harus perintah Streamlit pertama)
# ============================================================
st.set_page_config(
    page_title="Prediksi Harga Rumah",
    page_icon="🏠",
    layout="wide",
)

# ============================================================
# Bagian 2 - Konstanta aplikasi & rentang validasi
# ============================================================
MODEL_PATH = "model_housing_pipeline.pkl"

FITUR_NUMERIK = ["sqft_living", "sqft_lot", "bedrooms", "bathrooms", "yr_built"]
FITUR_KATEGORIKAL = ["waterfront", "floors", "condition"]
FITUR = FITUR_NUMERIK + FITUR_KATEGORIKAL

# Rentang validasi berdasarkan karakteristik dataset Housing
RENTANG_LATIH = {
    "sqft_living": (300, 10000),
    "sqft_lot": (500, 500000),
    "bedrooms": (1, 10),
    "bathrooms": (0.5, 6.0),
    "yr_built": (1900, 2025),
}

# Metrik hasil evaluasi dari Tahap A
METRIK_MODEL = {
    "R2": 0.6041,
    "MAE": 147232.94,
    "RMSE": 244640.47,
}

# ============================================================
# Bagian 3 - Caching & pemuatan model dengan error handling
# ============================================================
@st.cache_resource
def muat_model(path):
    """Memuat pipeline sekali saja ke memori."""
    return joblib.load(path)


try:
    model = muat_model(MODEL_PATH)
except FileNotFoundError:
    st.error(
        f"File model '{MODEL_PATH}' tidak ditemukan. "
        "Pastikan file berada satu folder dengan aplikasi."
    )
    st.stop()
except Exception as e:
    st.error(f"Model gagal dimuat: {e}")
    st.stop()

# ============================================================
# Bagian 4 - Header & informasi model
# ============================================================
st.title("🏠 Prediksi Harga Rumah")
st.write(
    "Masukkan spesifikasi rumah berdasarkan fitur utama untuk memperoleh estimasi harga jual."
)

with st.expander("ℹ️ Informasi Model & Metrik Evaluasi"):
    col1, col2, col3 = st.columns(3)
    col1.metric("R² Score", f"{METRIK_MODEL['R2']:.4f}")
    col2.metric("MAE", f"${METRIK_MODEL['MAE']:,.2f}")
    col3.metric("RMSE", f"${METRIK_MODEL['RMSE']:,.2f}")

    st.markdown(
        """
        - **Dataset:** `Housing.csv` (King County House Sales)
        - **Algoritma:** `RandomForestRegressor` (100 estimator) di dalam `Pipeline`
        - **Preprocessing:** `StandardScaler` (numerik) + `OneHotEncoder` (kategorikal)
        - **Fitur:** `sqft_living`, `sqft_lot`, `bedrooms`, `bathrooms`, `yr_built`,
          `waterfront`, `floors`, `condition`
        """
    )

# ============================================================
# Bagian 5 - Widget input pengguna (5 numerik + 3 kategorikal)
# ============================================================
st.subheader("Spesifikasi Rumah")

col_a, col_b = st.columns(2)

with col_a:
    sqft_living = st.number_input(
        "Luas Bangunan (sqft_living)", min_value=300, max_value=10000, value=2000, step=50
    )
    sqft_lot = st.number_input(
        "Luas Tanah (sqft_lot)", min_value=500, max_value=500000, value=7000, step=100
    )
    bedrooms = st.number_input(
        "Jumlah Kamar Tidur (bedrooms)", min_value=1, max_value=10, value=3, step=1
    )
    bathrooms = st.number_input(
        "Jumlah Kamar Mandi (bathrooms)", min_value=0.5, max_value=6.0, value=2.0, step=0.25
    )
    yr_built = st.number_input(
        "Tahun Dibangun (yr_built)", min_value=1900, max_value=2025, value=1995, step=1
    )

with col_b:
    # Nilai kategorikal dikirim sebagai string agar cocok dengan OneHotEncoder
    waterfront = st.selectbox(
        "Menghadap Perairan (waterfront)",
        options=["0", "1"],
        format_func=lambda x: "Tidak (0)" if x == "0" else "Ya (1)",
    )
    floors = st.selectbox(
        "Jumlah Lantai (floors)", options=["1.0", "1.5", "2.0", "2.5", "3.0"]
    )
    condition = st.selectbox(
        "Kondisi Rumah (condition 1-5)", options=["1", "2", "3", "4", "5"]
    )

# ============================================================
# Bagian 6 & 7 - Validasi, inferensi, dan visualisasi
# ============================================================
if st.button("Prediksi Harga Rumah"):
    nilai = {
        "sqft_living": sqft_living,
        "sqft_lot": sqft_lot,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "yr_built": yr_built,
        "waterfront": waterfront,
        "floors": floors,
        "condition": condition,
    }

    # Validasi dasar: luas bangunan dan tanah harus positif
    if sqft_living <= 0 or sqft_lot <= 0:
        st.error("Luas bangunan dan luas tanah harus lebih dari 0.")
    else:
        # Validasi ekstrapolasi
        luar = [
            f for f, (bawah, atas) in RENTANG_LATIH.items()
            if not (bawah <= nilai[f] <= atas)
        ]
        if luar:
            st.warning(
                "Nilai " + ", ".join(luar) + " berada di luar rentang data latih. "
                "Prediksi mungkin kurang akurat."
            )

        # Inferensi
        try:
            data = pd.DataFrame([nilai], columns=FITUR)
            hasil = float(model.predict(data)[0])
        except Exception as e:
            st.error(f"Prediksi gagal dilakukan: {e}")
        else:
            hasil = max(hasil, 0.0)  # Harga tidak boleh negatif

            st.subheader("Hasil Prediksi")
            st.metric("Estimasi Harga Rumah", f"${hasil:,.2f}")
            st.success(
                f"Estimasi harga jual rumah adalah sekitar **${hasil:,.0f}**."
            )

            # Visualisasi ringkasan fitur numerik (diskalakan agar terlihat di grafik batang)
            grafik = pd.DataFrame(
                {
                    "Nilai": [
                        sqft_living,
                        sqft_lot,
                        bedrooms * 500,
                        bathrooms * 500,
                        (yr_built - 1900) * 50,
                    ]
                },
                index=[
                    "sqft_living",
                    "sqft_lot",
                    "bedrooms (x500)",
                    "bathrooms (x500)",
                    "yr_built (scaled)",
                ],
            )
            st.bar_chart(grafik)
            st.caption(
                "Grafik menampilkan ringkasan spesifikasi numerik rumah yang dimasukkan. "
                "Hasil merupakan estimasi model, bukan jaminan harga pasar."
            )
