# Optimasi Random Forest AirPredict H+1

File utama:

```text
train_model_optimasi.py
```

Letakkan bersama:

```text
Data_ISPU_2022-2025.csv
```

Lalu jalankan:

```powershell
python train_model_optimasi.py
```

## Yang dilakukan script

### Strategi missing value

1. `drop_missing`
2. `median_imputation`

### Tuning

20 kombinasi Random Forest dipilih secara acak dari:

```text
n_estimators
max_depth
min_samples_split
min_samples_leaf
max_features
```

### Validasi waktu

```text
Fold 1
Train <= 2022
Validasi = 2023

Fold 2
Train <= 2023
Validasi = 2024
```

Konfigurasi dipilih berdasarkan rata-rata RMSE validasi terendah.

### Final test

```text
2025
```

Test 2025 tidak digunakan untuk memilih hyperparameter.

Agar perbandingan drop vs median fair, kedua strategi diuji pada
baris 2025 complete-case yang sama.

## Output

```text
hasil_optimasi/
├── kandidat_hyperparameter.csv
├── hasil_validasi_per_fold.csv
├── ringkasan_validasi.csv
├── best_configuration.json
├── perbandingan_test_2025.csv
├── hasil_prediksi_test_2025.csv
├── feature_importance_final.csv
└── model_final_metadata.json

model_ispu_h1.pkl
```

## Catatan

Proses tuning dapat memerlukan beberapa menit karena melakukan banyak
training Random Forest. Jika terlalu lama, ubah:

```python
N_ITER = 20
```

menjadi:

```python
N_ITER = 10
```

Untuk pencarian yang lebih luas, dapat dinaikkan menjadi 30 atau 40.
