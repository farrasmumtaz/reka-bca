# RekaBCA — Aplikasi Prediksi Harga Penutupan BBCA.JK (v2)

Aplikasi Streamlit untuk proyek akhir Datascape Academy 2026 (topik Time-Series). Pengguna memilih tanggal (maksimal **20 hari kerja** ke depan), lalu aplikasi menampilkan riwayat harga, kurva prediksi dalam **fraksi harga BEI**, dan rentang kemungkinan 80%.

> **Disclaimer:** Alat ini dibuat untuk **riset dan edukasi**, bukan saran investasi.

## Model & Evaluasi v2
- **Rentang data latih:** `2 Jan 2020 – 30 Nov 2026` (**1.614 baris** siap latih).
- **Model terpilih:** `RF_abs_error` Batch 1+2 (`max_depth=3`, `min_samples_leaf=25`, `criterion="absolute_error"`), **25 fitur** (18 fitur internal + 7 fitur eksternal `^JKSE`, `BBRI.JK`, `BMRI.JK`, `BBNI.JK`, `IDR=X`).
- **Hasil uji utama (323 hari):**
  - MAE kontinu: **`Rp109,02`** (fraksi BEI **`Rp109,07`**) vs Baseline Naive `Rp109,86` dan RF lama `Rp110,12`.
  - Akurasi arah: **`57,58%`** | F1 macro: **`0,576`** | ROC AUC: **`0,582`**.
  - Walk-forward (`2024-H1` s.d. `2026-FY`): menang **`5/5` periode**.
  - Kalibrasi rentang 80%: rata-rata **`76,72%`** (residual polos 250 hari terakhir).
- **Fitur teratas:** `bbca_vs_peer` (`0,1575`), `bbca_minus_ihsg` (`0,1179`), `close_ma5_ratio` (`0,0778`), `ret_1d` (`0,0772`).
- **Catatan jujur:** margin keunggulan terhadap baseline tipis (*shrinkage* OOF awal masih `alpha = 0.0`), dan `R² harga` yang tinggi (~`0,979`) tidak sama dengan `R² return` (`-0,0019`).

## Menjalankan di Komputer

```bash
pip install -r requirements.txt
python -m streamlit run app.py
```

Juga dapat dijalankan dari root repositori:
```bash
python -m streamlit run aplikasi/app.py
```

## Isi Folder
| File | Isi |
|---|---|
| `app.py` | Tampilan aplikasi Streamlit (termasuk tab Transparansi & Evaluasi) |
| `pipeline.py` | Pembersihan data, 25 fitur, fallback 6 ticker, simulasi 20 hari, pembulatan BEI |
| `model_bbca.joblib` | Artifact model v2 + metadata + pool residual polos 250 hari |
| `bbca_raw.csv` | Data harian BBCA.JK (2 Jan 2020 – 30 Nov 2026) |
| `cache_eksternal_v2.csv` | Cache lokal 5 ticker eksternal untuk mode fallback |
| `hasil_*_v2.csv` | Hasil evaluasi, walk-forward, dan kalibrasi yang ditampilkan di UI |
| `test_aplikasi.py` | Uji otomatis v2 (`python test_aplikasi.py` atau `pytest`) |
