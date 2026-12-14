<div align="center">

# 🏠 Prediksi Harga Rumah (King County Housing)

**Aplikasi web interaktif berbasis Streamlit untuk mengestimasi harga rumah menggunakan model Random Forest Regressor dalam Pipeline Scikit-learn.**

[![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.68.0-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.6.1-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Pandas](https://img.shields.io/badge/pandas-2.2.3-150458?logo=pandas&logoColor=white)](https://pandas.pydata.org/)

[🚀 **Live Demo**](https://prediksi-harga-rumah.streamlit.app) · [📊 **Dataset & Model**](#-dataset--model) · [🛠️ **Instalasi Lokal**](#️-instalasi--menjalankan-lokal)

</div>

---

## 📌 Tentang Proyek

Proyek ini merupakan tugas praktikum **Modul 10: Model Deployment dengan Streamlit**. Model regresi yang dilatih pada dataset `Housing.csv` dikemas dalam satu `Pipeline` Scikit-learn lalu di-deploy menjadi aplikasi web, sehingga pengguna dapat memperoleh estimasi harga rumah tanpa membuka notebook.

> ⚠️ **Catatan:** Hasil prediksi adalah estimasi statistik berdasarkan data historis, bukan jaminan harga pasar.

---

## ✨ Fitur Utama

- **Pipeline end-to-end**: `ColumnTransformer` (`StandardScaler` + `OneHotEncoder`) dan `RandomForestRegressor` disimpan sebagai satu file `.pkl`, sehingga praproses saat pelatihan dan inferensi selalu identik.
- **Caching model**: `@st.cache_resource` membuat model hanya dimuat sekali ke memori.
- **Validasi input berlapis**:
  - Batas minimum dan maksimum pada setiap `number_input`.
  - Penolakan prediksi jika luas bangunan atau luas tanah bernilai `<= 0`.
  - Peringatan ekstrapolasi jika input berada di luar rentang data latih.
- **Penanganan error**: `try-except` pada pemuatan model (`FileNotFoundError` dan error lain) serta proses prediksi, ditampilkan lewat `st.error` dan `st.stop()` agar aplikasi tidak crash.
- **Clamping hasil**: harga hasil prediksi tidak pernah negatif.
- **Informasi model**: panel R², MAE, RMSE, algoritma, praproses, dan daftar fitur.
- **Visualisasi**: grafik batang ringkasan spesifikasi numerik rumah yang dimasukkan.

---

## 🏗️ Arsitektur Sistem

```mermaid
flowchart TB
    subgraph TRAIN["TAHAP PELATIHAN - Google Colab"]
        A[("Dataset Housing.csv")] --> B["Train-Test Split"]
        B -->|fit| C["Pipeline<br/>Preprocessing + RandomForestRegressor"]
    end

    C -->|joblib.dump| M["model_housing_pipeline.pkl"]

    subgraph INFER["TAHAP INFERENSI - Aplikasi Streamlit"]
        D["Input Pengguna<br/>8 fitur"] --> E["Validasi Input<br/>dan Penanganan Error"]
        E -->|DataFrame sesuai urutan fitur| F["Pipeline.predict"]
        F --> G["Output<br/>Estimasi Harga dan Grafik Batang"]
    end

    M -->|joblib.load| F
```

---

## 📊 Dataset & Model

| Komponen | Keterangan |
| :--- | :--- |
| **Dataset** | `Housing.csv` (King County House Sales) |
| **Target** | `price` |
| **Fitur numerik** | `sqft_living`, `sqft_lot`, `bedrooms`, `bathrooms`, `yr_built` |
| **Fitur kategorikal** | `waterfront`, `floors`, `condition` |
| **Algoritma** | `RandomForestRegressor` (100 estimator) |
| **Praproses** | `StandardScaler` (numerik) + `OneHotEncoder` (kategorikal) |

> 💡 Fitur kategorikal (`waterfront`, `floors`, `condition`) diubah menjadi **string** saat pelatihan, sehingga aplikasi juga mengirimkannya sebagai string (misalnya `"1.0"`, bukan `1.0`) agar dikenali `OneHotEncoder`.

### 📈 Metrik Evaluasi (Data Uji)

| Metrik | Nilai | Interpretasi |
| :---: | :---: | :--- |
| **MAE** | `147,232.94` | Rata-rata selisih absolut prediksi sekitar USD 147 ribu |
| **RMSE** | `244,640.47` | Akar rata-rata kuadrat galat sekitar USD 245 ribu |
| **R²** | `0.6041` | 60,41% variasi harga dijelaskan oleh 8 fitur yang dipilih |

> 📝 R² sebesar 0,60 tergolong sedang. Harga rumah juga dipengaruhi faktor yang tidak ada di model ini, seperti lokasi (kode pos, koordinat) dan kualitas bangunan, jadi hasil prediksi sebaiknya dipakai sebagai gambaran kasar.

---

## 📂 Struktur Proyek

```text
housing/
├── app_housing.py                # Kode aplikasi Streamlit
├── model_housing_pipeline.pkl    # Pipeline hasil serialisasi joblib
├── requirements.txt              # Dependensi dengan versi tetap
├── README.md                     # Dokumentasi proyek
└── .gitignore                    # Mengabaikan .venv dan cache
```

---

## 🛠️ Instalasi & Menjalankan Lokal

### 1. Prasyarat
**Python 3.11** (atau 3.12). Versi yang sangat baru kadang belum memiliki paket siap pakai untuk pandas dan scikit-learn, sehingga pip mencoba mengompilasi dan gagal.

### 2. Clone repository
```bash
git clone https://github.com/USERNAME/prediksi-harga-rumah-streamlit.git
cd prediksi-harga-rumah-streamlit
```

### 3. Buat virtual environment
```bash
# Windows (PowerShell), memakai Python 3.11
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1

# macOS / Linux
python3.11 -m venv .venv
source .venv/bin/activate
```

### 4. Pasang dependensi
```bash
pip install -r requirements.txt
```

> ⚠️ File `.pkl` dilatih dengan scikit-learn **1.6.1**. Versi lain dapat memunculkan peringatan atau gagal memuat model, jadi pertahankan versi pada `requirements.txt`.

### 5. Jalankan aplikasi
```bash
streamlit run app_housing.py
```

Aplikasi terbuka di `http://localhost:8501`.

---

## 🧠 Alur Validasi & Inferensi

1. **Pemuatan model**: `model_housing_pipeline.pkl` dimuat lewat `muat_model()` yang di-cache.
2. **Input**: lima `st.number_input` untuk fitur numerik dan tiga `st.selectbox` untuk fitur kategorikal.
3. **Validasi**:
   - `sqft_living` atau `sqft_lot` bernilai `<= 0` → `st.error`, prediksi dibatalkan.
   - Ada nilai di luar `RENTANG_LATIH` → `st.warning`, prediksi tetap dihitung.
4. **Inferensi**: input dibentuk menjadi `pd.DataFrame` dengan urutan kolom sesuai `FITUR`, lalu `pipeline.predict()` dijalankan di dalam `try-except`.
5. **Output**: hasil di-*clamp* agar tidak negatif, lalu ditampilkan lewat `st.metric`, `st.success`, dan `st.bar_chart`.

### 📏 Rentang Validasi Ekstrapolasi

| Fitur | Batas Bawah | Batas Atas |
| :---: | :---: | :---: |
| `sqft_living` | 300 | 10,000 |
| `sqft_lot` | 500 | 500,000 |
| `bedrooms` | 1 | 10 |
| `bathrooms` | 0.5 | 6.0 |
| `yr_built` | 1900 | 2025 |

---

## ☁️ Deployment ke Streamlit Community Cloud

1. Unggah `app_housing.py`, `model_housing_pipeline.pkl`, dan `requirements.txt` ke repository GitHub. Jangan sertakan folder `.venv`.
2. Buka [share.streamlit.io](https://share.streamlit.io) dan masuk dengan akun GitHub.
3. Klik **Create app**, pilih repository, branch `main`, dan *Main file path* `app_housing.py`.
4. Buka **Advanced settings** dan pilih Python versi 3.11 agar sama dengan lingkungan lokal.
5. Klik **Deploy** dan tunggu instalasi dependensi selesai.

> 💡 Server Streamlit Cloud berbasis Linux sehingga nama file bersifat *case-sensitive*. Pastikan `model_housing_pipeline.pkl` di kode sama persis dengan nama file di repository.

---

## 🧰 Teknologi

- **Python**: bahasa pemrograman utama
- **Streamlit**: antarmuka web interaktif
- **Scikit-learn**: `Pipeline`, `ColumnTransformer`, `StandardScaler`, `OneHotEncoder`, `RandomForestRegressor`
- **Pandas** dan **NumPy**: manipulasi data
- **Joblib**: serialisasi dan pemuatan model

---

## 📄 Lisensi

Proyek ini dibuat untuk keperluan **Praktikum Data Mining, Modul 10: Model Deployment dengan Streamlit**. Bebas digunakan untuk pembelajaran dengan tetap mencantumkan atribusi.
