# Prediksi Harga Penutupan Saham BBCA

Aplikasi Streamlit untuk proyek akhir Datascape Academy 2026 (topik Time-Series). Pengguna memilih tanggal, lalu aplikasi menampilkan riwayat harga, kurva prediksi, dan rentang kemungkinan 80%.

Model: Random Forest yang memprediksi return hari berikutnya dari 21 fitur, diulang dengan simulasi untuk tanggal yang lebih jauh. Di data uji, model ini **belum mengalahkan** tebakan "harga besok = harga hari ini". Bukan saran investasi.

## Menjalankan di komputer

Butuh Python 3.12 atau lebih baru.

```
pip install -r requirements.txt
streamlit run app.py
```

## Mendapatkan link publik (Streamlit Community Cloud)

1. Buat repositori GitHub publik, lalu unggah seluruh isi folder ini, termasuk `model_bbca.joblib` dan folder `.streamlit`.
2. Buka https://share.streamlit.io dan masuk dengan akun GitHub.
3. Pilih **Create app**, lalu pilih repositorinya. Isi *Main file path* dengan `app.py`.
4. Di **Advanced settings**, pilih Python 3.12.
5. Tekan **Deploy**. Link `https://....streamlit.app` yang muncul adalah link aplikasi untuk form.

## Isi folder

| File | Isi |
|---|---|
| `app.py` | Tampilan aplikasi |
| `pipeline.py` | Pembersihan data, fitur, pelatihan, dan ramalan |
| `model_bbca.joblib` | Model final |
| `bbca_raw.csv` | Data harian BBCA.JK dari Yahoo Finance, 2 Januari 2020 sampai 30 November 2026 |
| `day3_hasil_evaluasi.csv`, `day4_uji_mundur.csv` | Hasil evaluasi yang ditampilkan di aplikasi |
| `test_aplikasi.py` | Uji otomatis (`pip install pytest`, lalu `pytest`) |

Jika versi pustaka diubah, latih ulang model dengan menjalankan notebook, karena file model terikat pada versi scikit-learn.
