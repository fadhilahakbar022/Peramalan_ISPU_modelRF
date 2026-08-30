# 🌤️ AirPredict H+1

**AirPredict H+1** adalah aplikasi berbasis web untuk memprediksi **Indeks Standar Pencemar Udara (ISPU) Kota Jakarta pada hari berikutnya (H+1)** menggunakan algoritma **Random Forest Regression Multi-Output** dan framework **Streamlit**.

Aplikasi memanfaatkan data kualitas udara dari **Open-Meteo Air Quality API** dan menghasilkan prediksi enam subindeks parameter pencemar:

- PM10
- PM2.5
- SO₂
- CO
- O₃
- NO₂

Nilai prediksi subindeks tertinggi digunakan sebagai **prediksi ISPU H+1**, sedangkan parameter dengan nilai tertinggi ditetapkan sebagai **parameter dominan H+1**.

---

## 📌 Judul Penelitian

**Implementasi Algoritma Random Forest untuk Prediksi Indeks Standar Pencemaran Udara (ISPU) Berbasis Framework Streamlit Studi Kasus Kota Jakarta**

**Penulis:** Muh. Fadhilah Akbar  
**Program Studi:** Sistem Informasi  
**Universitas:** Universitas Gunadarma  
**Tahun:** 2026

---

## 🎯 Tujuan

Project ini dikembangkan untuk:

1. Memprediksi enam subindeks parameter pencemar pada hari berikutnya (H+1).
2. Menentukan nilai ISPU H+1 berdasarkan nilai subindeks prediksi tertinggi.
3. Menentukan parameter dominan H+1.
4. Menampilkan kategori kualitas udara.
5. Memberikan rekomendasi aktivitas berdasarkan hasil prediksi.
6. Menyajikan hasil prediksi melalui dashboard web yang mudah digunakan.

---

## ⚙️ Alur Sistem

```text
Open-Meteo Air Quality API
            ↓
Data Konsentrasi 24 Jam
            ↓
Rata-rata PM10, PM2.5, SO2, CO, O3, NO2
            ↓
Konversi Konsentrasi → Subindeks ISPU
            ↓
6 Subindeks Hari ke-t
            ↓
Random Forest Regression Multi-Output
            ↓
6 Prediksi Subindeks H+1
            ↓
Nilai Maksimum
            ↓
ISPU H+1 + Parameter Dominan
            ↓
Kategori Kualitas Udara
            ↓
Rekomendasi Aktivitas
            ↓
Dashboard Streamlit
```

---

## 🤖 Model Machine Learning

Model menggunakan **RandomForestRegressor** dengan pendekatan **multi-output regression**.

### Input Model

```text
pm10
pm25
so2
co
o3
no2
```

### Target Model

```text
target_pm10_h1
target_pm25_h1
target_so2_h1
target_co_h1
target_o3_h1
target_no2_h1
```

### Konfigurasi Random Forest

```python
RandomForestRegressor(
    n_estimators=350,
    max_depth=12,
    min_samples_split=4,
    min_samples_leaf=5,
    max_features="sqrt",
    random_state=42,
    n_jobs=-1
)
```

Model final disimpan dalam file:

```text
model_parameter_h1.pkl
```

---

## 📊 Hasil Evaluasi

Evaluasi prediksi nilai ISPU H+1 menghasilkan:

| Metrik | Nilai |
|---|---:|
| MAE | 12.4212 |
| MSE | 261.6802 |
| RMSE | 16.1765 |
| R² | 0.4722 |
| Accuracy Kategori ISPU | 77.25% |
| Weighted F1-Score | 72.87% |
| Accuracy Parameter Dominan | 89.79% |

---

## 🚦 Kategori ISPU

| Nilai ISPU | Kategori |
|---:|---|
| 0–50 | Baik |
| 51–100 | Sedang |
| 101–200 | Tidak Sehat |
| 201–300 | Sangat Tidak Sehat |
| >300 | Berbahaya |

---

## ✨ Fitur Aplikasi

AirPredict H+1 menyediakan:

- Prediksi nilai ISPU H+1
- Prediksi enam subindeks parameter H+1
- Parameter dominan H+1
- Kategori kualitas udara
- Rekomendasi aktivitas
- Perbandingan subindeks kondisi saat ini dengan prediksi H+1
- Diagram prediksi enam parameter
- Tren konsentrasi kualitas udara selama 24 jam terakhir
- Informasi singkat mengenai masing-masing parameter pencemar

---

## 🛠️ Teknologi

Project ini menggunakan:

- Python
- Pandas
- NumPy
- Scikit-learn
- Joblib
- Streamlit
- Plotly
- Requests
- Open-Meteo Air Quality API

---

## 📁 Struktur Project

```text
AirPredict-H1/
│
├── app.py
├── model_parameter_h1.pkl
├── requirements.txt
├── README.md
└── .gitignore
```

Folder virtual environment seperti `.venv/` atau `venv/` tidak perlu dimasukkan ke repository GitHub.

---

## 📦 Requirements

Contoh isi `requirements.txt`:

```txt
streamlit
pandas
numpy
scikit-learn==1.7.2
joblib
requests
plotly
```

Versi `scikit-learn==1.7.2` digunakan agar sesuai dengan versi yang digunakan saat model disimpan.

---

## 💻 Menjalankan Aplikasi Secara Lokal

### 1. Clone Repository

```bash
git clone https://github.com/USERNAME/NAMA-REPOSITORY.git
```

### 2. Masuk ke Folder Project

```bash
cd NAMA-REPOSITORY
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Jalankan Streamlit

```bash
python -m streamlit run app.py
```

Aplikasi biasanya dapat diakses melalui:

```text
http://localhost:8501
```

---

## ☁️ Deployment Streamlit Community Cloud

1. Upload seluruh file project ke GitHub.
2. Buka **Streamlit Community Cloud**.
3. Login menggunakan akun GitHub.
4. Pilih repository AirPredict H+1.
5. Pilih branch:

```text
main
```

6. Masukkan Main file path:

```text
app.py
```

7. Klik **Deploy**.

Setelah proses selesai, aplikasi dapat diakses melalui URL Streamlit yang diberikan.

---

## 🔄 Update Project ke GitHub

Setelah melakukan perubahan pada project:

```bash
git add .
git commit -m "Update AirPredict"
git push origin main
```

Streamlit Community Cloud akan memperbarui aplikasi berdasarkan perubahan pada repository.

---

## 📝 Catatan

- Aplikasi menggunakan data kualitas udara yang tersedia melalui Open-Meteo Air Quality API.
- Data konsentrasi terlebih dahulu dikonversi menjadi subindeks ISPU sebelum digunakan sebagai input model.
- Grafik tren 24 jam menunjukkan kondisi kualitas udara sebelum proses prediksi dan bukan hasil forecast langsung dari Random Forest.
- Hasil yang ditampilkan merupakan prediksi model dan dapat berbeda dengan kondisi aktual pada hari berikutnya.
- Rekomendasi aktivitas bersifat informasi umum sebagai pertimbangan tambahan bagi pengguna.

---

## 👨‍💻 Author

**Muh. Fadhilah Akbar**  
Sistem Informasi — Universitas Gunadarma

---

## 📄 License

Project ini dikembangkan untuk keperluan penelitian dan akademik.
