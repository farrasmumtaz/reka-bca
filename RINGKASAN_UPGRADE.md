# Ringkasan Eksperimen Upgrade Model RekaBCA (v2)

> **Catatan keamanan:** Eksperimen dijalankan terisolasi melalui [eksperimen_upgrade_model.py](file:///c:/Datascape/eksperimen_upgrade_model.py). File produksi (`aplikasi/model_bbca.joblib`, `aplikasi/pipeline.py`, `aplikasi/app.py`, dan notebook asli) **tidak diubah**.
>
> **Catatan repositori:** Direktori `c:\Datascape` tidak memiliki `.git` dan `PENJELASAN_MODEL.md` tidak tersedia secara lokal, sehingga baseline diambil dari `aplikasi/pipeline.py`, `BBCA_Day1-5_final.ipynb`, `aplikasi/day3_hasil_evaluasi.csv`, dan `aplikasi/day4_uji_mundur.csv`.

## 1. Data & Reproduksi Baseline
- Data BBCA bersih: **1.664 baris** (`2020-01-02` s.d. `2026-11-30`).
- Split kronologis 80/20:
  - Train: **1.291 baris** (`2020-03-11` s.d. `2025-07-30`).
  - Test: **323 baris** (`2025-07-31` s.d. `2026-11-27`).
- Cache eksternal (`cache_eksternal_v2.csv`): **1.805 baris** (`2020-01-01` s.d. `2026-12-01`) dari Yahoo Finance (`^JKSE`, `BBRI.JK`, `BMRI.JK`, `BBNI.JK`, `IDR=X`), digabungkan hanya dengan `ffill()` (tanpa `bfill()`).
- Reproduksi baseline **cocok tepat**:
  - `Baseline_naive`: MAE **Rp109,86** (RMSE Rp151,13, MAPE 1,65%).
  - `RF_lama_21fitur`: MAE **Rp110,12** (RMSE Rp151,34, MAPE 1,66%).

## 2. Perbandingan Model Utama (Test Split: 323 Hari)
Data lengkap tersimpan di [hasil_eksperimen_v2.csv](file:///c:/Datascape/hasil_eksperimen_v2.csv).

| Batch | Model | MAE (Rp) | MAE BEI (Rp) | RMSE (Rp) | MAPE (%) | R2 Harga | R2 Return | Akurasi Arah (%) | F1 Macro | Balanced Acc (%) | ROC AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | `Baseline_naive` | 109,86 | 109,86 | 151,13 | 1,65 | 0,9795 | -0,0010 | 53,54 | 0,349 | 50,00 | 0,500 |
| Baseline | `RF_lama_21fitur` | 110,12 | 110,09 | 151,34 | 1,66 | 0,9794 | -0,0007 | 52,86 | 0,518 | 54,20 | 0,571 |
| Batch 1 | `RF_abs_error` | 109,65 | 110,12 | 151,64 | 1,65 | 0,9793 | -0,0104 | **60,27** | **0,596** | **59,69** | 0,571 |
| Batch 1 | `GB_huber` | 110,68 | 110,60 | 154,24 | 1,67 | 0,9786 | -0,0597 | 56,90 | 0,567 | 56,69 | 0,568 |
| Batch 1 | `Ridge` | 110,45 | 110,51 | 151,62 | 1,66 | 0,9793 | -0,0070 | 51,85 | 0,510 | 53,07 | 0,552 |
| Batch 1 | `Huber` | 109,49 | 109,55 | 151,76 | 1,65 | 0,9793 | -0,0130 | 54,88 | 0,547 | 54,75 | 0,548 |
| **Batch 1+2** | **`RF_abs_error`** | **109,02** | **109,07** | **151,12** | **1,64** | **0,9795** | -0,0019 | 57,58 | 0,576 | 57,84 | **0,582** |
| Batch 1+2 | `GB_huber` | 110,43 | 110,20 | 153,33 | 1,67 | 0,9789 | -0,0379 | 57,91 | 0,578 | 58,63 | 0,577 |
| Batch 1+2 | `Ridge` | 110,27 | 109,64 | 151,99 | 1,66 | 0,9792 | -0,0119 | 52,19 | 0,518 | 53,05 | 0,553 |
| Batch 1+2 | `Huber` | 110,11 | 109,78 | 152,80 | 1,67 | 0,9790 | -0,0305 | 51,18 | 0,511 | 51,10 | 0,546 |

**Temuan tambahan:**
- **Target `volatility-scaled return`**: memperburuk MAE pada semua model yang diuji (`Ridge_volscaled`, `Huber_volscaled`, `GB_huber_volscaled` di kedua batch).
- **Shrinkage ke nol**: pencarian `alpha` pada OOF `TimeSeriesSplit(5)` selalu memilih `alpha = 0.0` (kembali ke `Baseline_naive` Rp109,86). Artinya sinyal return harian sangat lemah terhadap noise sehingga secara rata-rata CV ketat, tidak mengambil posisi berisiko masih sedikit lebih rendah MAE-nya (`0.010432` vs `0.010510`).
- **Pembulatan fraksi harga BEI** (`bulatkan_fraksi_bei`): efek terhadap MAE sangat kecil (±Rp0,05 hingga ±Rp0,62). Untuk pemenang `Batch1+Batch2 RF_abs_error`, MAE berubah dari **Rp109,02** (kontinu) menjadi **Rp109,07** (fraksi BEI), tetap lebih rendah dari `Baseline_naive` (Rp109,86).

## 3. Model Pemenang & Fitur Paling Berpengaruh
- **Pemenang CV & Test Split:** `[Batch1+Batch2] RF_abs_error` (`max_depth=3`, `min_samples_leaf=25`, `criterion="absolute_error"`).
- **Apakah mengalahkan Baseline Naive?** **Ya**, pada MAE harga (**Rp109,02 vs Rp109,86**, selisih **-Rp0,84** atau **-0,77%**), RMSE (Rp151,12 vs Rp151,13), MAPE (1,64% vs 1,65%), akurasi arah (57,58% vs 53,54%), F1 macro (0,576 vs 0,349), dan ROC AUC (0,582 vs 0,500).
- **Top 10 fitur paling berpengaruh (`B2_RF_abs_error`):**
  1. `bbca_vs_peer` (0,1575)
  2. `bbca_minus_ihsg` (0,1179)
  3. `close_ma5_ratio` (0,0778)
  4. `ret_1d` (0,0772)
  5. `ihsg_ret_1d` (0,0585)
  6. `ihsg_ret_5d` (0,0459)
  7. `close_ma20_ratio` (0,0441)
  8. `usdidr_ret_5d` (0,0358)
  9. `ret_lag2` (0,0345)
  10. `ret_5d` (0,0318)

## 4. Walk-Forward Evaluation (Expanding Window)
Menguji `[Batch1+Batch2] RF_abs_error` vs `Baseline_naive` pada 5 potongan periode (data tersimpan di [hasil_walkforward_v2.csv](file:///c:/Datascape/hasil_walkforward_v2.csv)):

| Periode | Jumlah Hari | MAE Naive (Rp) | MAE Model (Rp) | Selisih (Rp) | Menang |
|---|---:|---:|---:|---:|---|
| `2024-H1` | 110 | 107,73 | 107,39 | -0,34 | **Ya** |
| `2024-H2` | 127 | 106,50 | 105,52 | -0,97 | **Ya** |
| `2025-H1` | 109 | 134,86 | 134,49 | -0,37 | **Ya** |
| `2025-H2` | 127 | 97,83 | 96,08 | -1,75 | **Ya** |
| `2026-FY` | 218 | 111,17 | 110,73 | -0,44 | **Ya** |

Model menang konsisten **5 dari 5 periode** (meskipun margin kemenangannya kecil, Rp0,34–Rp1,75 per hari).

## 5. Kalibrasi Rentang Prediksi 80% (1–20 Hari Kerja)
Perbandingan cakupan aktual persentil 10–90 (data tersimpan di [hasil_kalibrasi_v2.csv](file:///c:/Datascape/hasil_kalibrasi_v2.csv)):

| Horizon | Jumlah Uji | Cakupan Polos (%) | Cakupan Vol-Scaled (%) |
|---:|---:|---:|---:|
| +1 | 61 | 72,13 | 73,77 |
| +5 | 61 | 78,69 | 78,69 |
| +10 | 61 | 83,61 | 80,33 |
| +15 | 61 | 77,05 | 75,41 |
| +20 | 61 | 72,13 | 65,57 |
| **Rata-rata** | — | **76,72%** | **74,75%** |

- Kedua metode membaik dibandingkan cakupan lama (~73%), dengan **residual polos** (`76,72%`) sedikit lebih dekat ke target 80% daripada **vol-scaled** (`74,75%`) yang mulai *undercover* di horizon panjang (+20: 65,57%).

## 6. Rekomendasi Promosi ke Produksi
**Rekomendasi: Boleh dipromosikan secara bertahap (hati-hati), dengan catatan dependensi data eksternal.**

Alasan:
1. `[Batch1+Batch2] RF_abs_error` secara konsisten mengalahkan `Baseline_naive` di test split utama (**-Rp0,84**) dan di **5/5 periode walk-forward** (2024–2026), dengan metrik arah yang jauh lebih baik (ROC AUC 0,582, F1 macro 0,576).
2. Jika ingin menghindari ketergantungan pada API `yfinance` untuk 5 ticker eksternal saat inferensi live, `[Batch1] RF_abs_error` (internal saja, tanpa eksternal) juga sudah sedikit mengalahkan baseline (**Rp109,65 vs Rp109,86**, Akurasi Arah **60,27%**).
3. **Catatan penting:** Karena shrinkage OOF masih memilih `alpha = 0.0`, margin keunggulan model terhadap tebakan naive tetap tipis. Peringatan edukatif di aplikasi Streamlit sebaiknya **tetap dipertahankan**.

### Daftar penyesuaian minimal di `aplikasi/` (jika disetujui)
1. **Latih ulang `aplikasi/model_bbca.joblib`** menggunakan versi `scikit-learn` yang sama dengan environment runtime aplikasi (`1.10.0` di `aplikasi/requirements.txt`) memakai pipeline pemenang (`Winsorizer` + `StandardScaler` + `RF_abs_error`).
2. **Perbarui `aplikasi/pipeline.py`:**
   - Ganti daftar `FITUR` dan `WINSOR` ke skema Batch 1 (18 fitur) atau Batch 1+2 (25 fitur).
   - Tambahkan helper `bulatkan_fraksi_bei(harga)` dan terapkan hanya pada output akhir di `ramal()`.
   - Jika memakai Batch 2, tambahkan pengambilan/caching `^JKSE`, `BBRI.JK`, `BMRI.JK`, `BBNI.JK`, `IDR=X` dengan penggabungan `ffill()` saja.
3. **Perbarui `aplikasi/app.py`:**
   - Perbarui tab "Kinerja model" dan "Cara kerja" dengan metrik v2 terbaru (`day3_hasil_evaluasi.csv` & `day4_uji_mundur.csv`).
