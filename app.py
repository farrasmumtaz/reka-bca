"""Aplikasi prediksi harga penutupan BBCA (Datascape Academy 2026).

Jalankan: streamlit run app.py
"""
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st

import pipeline as pl

FOLDER = Path(__file__).parent
BIRU, TINTA, ABU = "#257de0", "#191919", "#666666"
RENTANG = {"3 bulan": 63, "6 bulan": 126, "1 tahun": 252, "3 tahun": 756, "Semua": None}

st.set_page_config(page_title="Prediksi Harga BBCA", layout="wide")


def rupiah(x):
    return "Rp" + f"{x:,.0f}".replace(",", ".")


def persen(x):
    return f"{x:+.2f}%".replace(".", ",")


def tanggal_id(t):
    bulan = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]
    return f"{t.day} {bulan[t.month - 1]} {t.year}"


@st.cache_resource
def muat_model():
    return joblib.load(FOLDER / "model_bbca.joblib")


@st.cache_data
def muat_data():
    return pl.bersihkan(pd.read_csv(FOLDER / "bbca_raw.csv", parse_dates=["Date"]))


@st.cache_data(ttl=3600, show_spinner="Mengambil data dari Yahoo Finance...")
def muat_data_terbaru():
    import yfinance as yf
    df = yf.download("BBCA.JK", start="2020-01-01", auto_adjust=False, progress=False, timeout=20)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.reset_index()
    df["Date"] = pd.to_datetime(df["Date"]).dt.tz_localize(None)
    # Harga hari ini belum final sebelum bursa tutup, jadi baris itu dibuang.
    kini = pd.Timestamp.now(tz="Asia/Jakarta").tz_localize(None)
    if kini.hour < 17:
        df = df[df["Date"] < kini.normalize()]
    df = pl.bersihkan(df)
    if len(df) < 300:
        raise ValueError("data yang diterima tidak lengkap")
    return df


@st.cache_data(show_spinner="Menghitung prediksi...")
def hitung_ramalan(df, horizon):
    return pl.ramal(muat_model(), df, horizon)


st.title("Prediksi Harga Penutupan Saham BBCA")
st.write("Pilih tanggal, lalu lihat perkiraan harga penutupan beserta rentang kemungkinannya.")

with st.sidebar:
    st.header("Pengaturan")
    terbaru = st.toggle("Pakai data terbaru", value=False,
                        help="Mengambil harga terakhir dari Yahoo Finance. Jika mati, dipakai data proyek.")
    df = muat_data()
    if terbaru:
        try:
            df = muat_data_terbaru()
        except Exception:
            st.warning("Data terbaru tidak bisa diambil. Aplikasi memakai data proyek.")
    terakhir = df["Date"].iloc[-1]
    pilihan = pl.tanggal_berikutnya(terakhir, pl.MAKS_HORIZON)
    # Kunci memuat tanggal data, supaya batas kalender ikut berubah saat data diganti.
    target = st.date_input("Prediksi sampai tanggal", value=pilihan[9].date(),
                           min_value=pilihan[0].date(), max_value=pilihan[-1].date(),
                           format="DD/MM/YYYY", key=f"target_{terakhir:%Y%m%d}")
    rentang = st.selectbox("Riwayat yang ditampilkan", list(RENTANG), index=1)
    st.caption(f"Data sampai {tanggal_id(terakhir)}. Prediksi maksimal {pl.MAKS_HORIZON} hari kerja; "
               "libur bursa tidak diperhitungkan.")

horizon = int((pilihan <= pd.Timestamp(target)).sum())
ramalan = hitung_ramalan(df, horizon)
akhir, harga_kini = ramalan.iloc[-1], float(df["Close"].iloc[-1])
if akhir["Date"].date() != target:
    st.info(f"Tanggal yang dipilih jatuh di akhir pekan. Ditampilkan prediksi untuk {tanggal_id(akhir['Date'])}.")

k1, k2, k3 = st.columns([1, 1, 1.4])
k1.metric(f"Harga terakhir ({tanggal_id(terakhir)})", rupiah(harga_kini))
k2.metric(f"Prediksi {tanggal_id(akhir['Date'])}", rupiah(akhir["prediksi"]),
          persen((akhir["prediksi"] / harga_kini - 1) * 100))
k3.metric("Rentang kemungkinan (80%)", f"{rupiah(akhir['bawah'])} - {rupiah(akhir['atas'])[2:]}")

# Grafik: riwayat + kurva prediksi. Prediksi disambung dari harga terakhir.
n = RENTANG[rentang]
riwayat = df[["Date", "Close"]].tail(n) if n else df[["Date", "Close"]]
riwayat = riwayat.rename(columns={"Close": "Harga"}).assign(Seri="Harga aktual")
sambung = pd.DataFrame({"Date": [terakhir], "bawah": harga_kini, "prediksi": harga_kini, "atas": harga_kini})
kurva = pd.concat([sambung, ramalan], ignore_index=True)
garis = pd.concat([riwayat, kurva[["Date", "prediksi"]].rename(columns={"prediksi": "Harga"}).assign(Seri="Prediksi")])

sumbu_x = alt.X("Date:T", title=None, axis=alt.Axis(grid=False, format="%d/%m/%y", labelColor=ABU, tickCount=8))
sumbu_y = alt.Y("Harga:Q", title="Harga penutupan (Rp)", scale=alt.Scale(zero=False),
                axis=alt.Axis(labelExpr="replace(format(datum.value, ',.0f'), ',', '.')", gridColor="#e6e6e6", labelColor=ABU, titleColor=ABU))
pita = alt.Chart(kurva).mark_area(color=BIRU, opacity=0.18).encode(
    x=sumbu_x, y=alt.Y("bawah:Q", title="Harga penutupan (Rp)", scale=alt.Scale(zero=False)), y2="atas:Q")
lini = alt.Chart(garis).mark_line(strokeWidth=2).encode(
    x=sumbu_x, y=sumbu_y,
    color=alt.Color("Seri:N", scale=alt.Scale(domain=["Harga aktual", "Prediksi"], range=[TINTA, BIRU]),
                    legend=alt.Legend(orient="top", title=None)))
dekat = alt.selection_point(nearest=True, on="pointerover", fields=["Date"], empty=False)
titik = alt.Chart(garis).mark_point(size=70, filled=True).encode(
    x=sumbu_x, y=sumbu_y, color=alt.Color("Seri:N", legend=None),
    opacity=alt.condition(dekat, alt.value(1), alt.value(0)),
    tooltip=[alt.Tooltip("Seri:N"), alt.Tooltip("Date:T", title="Tanggal", format="%d/%m/%Y"),
             alt.Tooltip("Harga:Q", title="Harga (Rp)", format=",.0f")]).add_params(dekat)
st.altair_chart((pita + lini + titik).properties(height=430), width="stretch")
st.caption("Area biru muda: 80% jalur simulasi berada di dalamnya. Makin jauh tanggalnya, makin lebar rentangnya.")

tab_tabel, tab_kinerja, tab_metode = st.tabs(["Tabel prediksi", "Kinerja model", "Cara kerja"])

with tab_tabel:
    tabel = ramalan.assign(Tanggal=ramalan["Date"].dt.strftime("%d/%m/%Y"))
    for lama, baru in [("prediksi", "Prediksi"), ("bawah", "Batas bawah"), ("atas", "Batas atas")]:
        tabel[baru] = tabel[lama].map(rupiah)
    st.dataframe(tabel[["Tanggal", "Prediksi", "Batas bawah", "Batas atas"]], hide_index=True, width="stretch")
    st.download_button("Unduh CSV", ramalan.round({"bawah": 2, "prediksi": 2, "atas": 2}).to_csv(index=False), "prediksi_bbca.csv", "text/csv")

with tab_kinerja:
    st.warning("Model ini belum lebih akurat daripada tebakan sederhana \"harga besok sama dengan harga hari ini\". "
               "Pakai sebagai bahan belajar, bukan dasar jual beli saham.")
    st.subheader("Prediksi satu hari ke depan, data uji")
    st.dataframe(pd.read_csv(FOLDER / "day3_hasil_evaluasi.csv").round(3), hide_index=True, width="stretch")
    st.subheader("Prediksi beberapa hari ke depan, data uji")
    mundur = pd.read_csv(FOLDER / "day4_uji_mundur.csv")
    st.dataframe(mundur[mundur["horizon"].isin([1, 5, 10, 20])].round(1).rename(columns={
        "horizon": "Hari ke depan", "jumlah_uji": "Jumlah uji", "cakupan rentang 80% (%)": "Masuk rentang 80% (%)"}),
        hide_index=True, width="stretch")
    st.caption(f"Rentang 80% rata-rata hanya memuat {mundur['cakupan rentang 80% (%)'].mean():.0f}% harga sebenarnya "
               "di data uji, jadi risiko aslinya lebih besar daripada yang digambarkan.")

with tab_metode:
    st.markdown(
        "1. Model Random Forest membaca 21 fitur, antara lain return beberapa hari terakhir, posisi harga terhadap "
        "rata-rata bergerak, volatilitas, RSI, dan hari perdagangan.\n"
        "2. Model memperkirakan return besok, lalu return itu diubah menjadi harga.\n"
        "3. Untuk tanggal yang lebih jauh, langkah ini diulang pada 500 jalur simulasi. Setiap jalur diberi kejutan "
        "acak yang diambil dari pergerakan nyata 250 hari terakhir.\n"
        "4. Angka prediksi adalah nilai tengah seluruh jalur.")
    st.caption("Sumber data: Yahoo Finance (BBCA.JK), harga penutupan yang sudah disesuaikan dengan stock split.")
