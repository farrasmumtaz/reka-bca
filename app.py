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

# Palet warna (Biru BCA resmi dari CIM: #0066AE)
BIRU = "#0066AE"
BIRU_TERANG = "#3898EC"
TINTA = "#0F172A"
ABU = "#64748B"
GARIS = "#E2E8F0"
HIJAU = "#059669"
MERAH = "#DC2626"

RENTANG = {"3 bulan": 63, "6 bulan": 126, "1 tahun": 252, "3 tahun": 756, "Semua": None}
RENTANG_LABEL = {
    "3 bulan": "3B",
    "6 bulan": "6B",
    "1 tahun": "1T",
    "3 tahun": "3T",
    "Semua": "Semua",
}

st.set_page_config(
    page_title="Prediksi Harga BBCA",
    page_icon=":chart_with_upwards_trend:",
    layout="wide",
    initial_sidebar_state="auto",
)

# Styling modern bernuansa institusi finansial (merujuk pola Mercury/Stripe/TradingView)
st.markdown(
    f"""
    <style>
    /* Tata letak utama */
    .block-container {{
        padding-top: 4.5rem;  /* di bawah bilah atas Streamlit */
        padding-bottom: 2.5rem;
        max-width: 1280px;
    }}

    /* Sidebar lebih rapi */
    section[data-testid="stSidebar"] {{
        background-color: #FFFFFF;
        border-right: 1px solid {GARIS};
    }}
    section[data-testid="stSidebar"] .block-container {{
        padding-top: 1.5rem;
    }}

    /* Hero header card */
    .bbca-hero {{
        background: linear-gradient(135deg, #FFFFFF 0%, #F0F6FC 100%);
        border: 1px solid {GARIS};
        border-left: 5px solid {BIRU};
        border-radius: 14px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1.1rem;
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 1rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    }}
    .bbca-title-wrap {{
        display: flex;
        flex-direction: column;
        gap: 0.25rem;
    }}
    .bbca-ticker-row {{
        display: flex;
        align-items: center;
        gap: 0.5rem;
        margin-bottom: 0.15rem;
    }}
    .bbca-badge {{
        display: inline-flex;
        align-items: center;
        padding: 0.18rem 0.6rem;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.04em;
        background-color: #E0EEFA;
        color: {BIRU};
    }}
    .bbca-badge-live {{
        background-color: #DCFCE7;
        color: #166534;
    }}
    .bbca-badge-muted {{
        background-color: #F1F5F9;
        color: #475569;
    }}
    .bbca-title {{
        font-size: 1.65rem !important;
        font-weight: 700;
        color: {TINTA};
        margin: 0;
        line-height: 1.2;
        letter-spacing: -0.02em;
    }}
    .bbca-subtitle {{
        font-size: 0.92rem;
        color: {ABU};
        margin: 0;
    }}
    .bbca-meta {{
        text-align: right;
        font-size: 0.8rem;
        color: {ABU};
        line-height: 1.5;
    }}
    .bbca-meta strong {{
        color: {TINTA};
        font-weight: 600;
    }}

    /* KPI metric cards: angka sejajar (tabular-nums) & bayangan halus */
    div[data-testid="stMetric"] {{
        background-color: #FFFFFF;
        border: 1px solid {GARIS};
        border-radius: 12px;
        padding: 0.95rem 1.1rem;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
        transition: border-color 0.15s ease, box-shadow 0.15s ease;
    }}
    div[data-testid="stMetric"]:hover {{
        border-color: #CBD5E1;
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.05);
    }}
    div[data-testid="stMetric"] label {{
        color: {ABU} !important;
        font-size: 0.8rem !important;
        font-weight: 600 !important;
        letter-spacing: 0.01em;
    }}
    div[data-testid="stMetricValue"] {{
        color: {TINTA} !important;
        font-variant-numeric: tabular-nums;
        font-weight: 700 !important;
        font-size: 1.45rem !important;
    }}
    div[data-testid="stMetricDelta"] {{
        font-variant-numeric: tabular-nums;
        font-weight: 600 !important;
    }}

    /* Kolom turun ke baris berikutnya kalau sempit, supaya angka tidak terpotong */
    .st-key-kpi div[data-testid="stHorizontalBlock"],
    .st-key-kepala_grafik div[data-testid="stHorizontalBlock"] {{
        flex-wrap: wrap;
    }}
    .st-key-kpi div[data-testid="stColumn"] {{
        flex: 1 1 215px !important;
        min-width: 215px !important;
    }}
    .st-key-kepala_grafik div[data-testid="stColumn"] {{
        flex: 1 1 290px !important;
        min-width: 290px !important;
    }}

    /* Kartu konten utama (chart, tab panel) */
    div[data-testid="stVerticalBlockBorderWrapper"] {{
        background-color: #FFFFFF;
        border: 1px solid {GARIS} !important;
        border-radius: 14px !important;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.03);
    }}

    /* Tabs lebih bersih */
    button[data-baseweb="tab"] {{
        font-weight: 600 !important;
        font-size: 0.9rem !important;
        padding-top: 0.6rem !important;
        padding-bottom: 0.6rem !important;
    }}
    button[data-baseweb="tab"][aria-selected="true"] {{
        color: {BIRU} !important;
    }}

    /* Step cards pada tab Cara kerja */
    .step-card {{
        background: #F8FAFC;
        border: 1px solid {GARIS};
        border-radius: 12px;
        padding: 1rem 1.15rem;
        height: 100%;
    }}
    .step-num {{
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 26px;
        height: 26px;
        border-radius: 8px;
        background-color: {BIRU};
        color: #FFFFFF;
        font-size: 0.8rem;
        font-weight: 700;
        margin-bottom: 0.55rem;
    }}
    .step-title {{
        font-size: 0.98rem;
        font-weight: 700;
        color: {TINTA};
        margin: 0 0 0.35rem 0;
    }}
    .step-desc {{
        font-size: 0.86rem;
        color: #475569;
        line-height: 1.5;
        margin: 0;
    }}

    /* Footer ringan */
    .bbca-footer {{
        margin-top: 1.75rem;
        padding-top: 0.9rem;
        border-top: 1px solid {GARIS};
        font-size: 0.78rem;
        color: {ABU};
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        gap: 0.5rem;
    }}

    @media (max-width: 1200px) {{
        .bbca-meta {{
            text-align: left;
        }}
    }}
    @media (max-width: 768px) {{
        .bbca-title {{
            font-size: 1.35rem !important;
        }}
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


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


def buat_grafik_ramalan(df, ramalan, terakhir, harga_kini, rentang):
    """Grafik utama riwayat + kurva prediksi + pita kepercayaan 80% + crosshair interaktif."""
    n = RENTANG[rentang]
    riwayat = df[["Date", "Close"]].tail(n) if n else df[["Date", "Close"]]
    riwayat = riwayat.rename(columns={"Close": "Harga"}).assign(Seri="Harga aktual")
    sambung = pd.DataFrame({
        "Date": [terakhir],
        "bawah": [harga_kini],
        "prediksi": [harga_kini],
        "atas": [harga_kini],
    })
    kurva = pd.concat([sambung, ramalan], ignore_index=True)
    garis = pd.concat([
        riwayat,
        kurva[["Date", "prediksi"]].rename(columns={"prediksi": "Harga"}).assign(Seri="Prediksi"),
    ], ignore_index=True)

    # Skala sumbu Y dinamis dengan ruang napas atas-bawah
    semua_harga = pd.concat([riwayat["Harga"], kurva["bawah"], kurva["atas"]], ignore_index=True)
    y_min, y_max = float(semua_harga.min()), float(semua_harga.max())
    pad = max((y_max - y_min) * 0.08, 50.0)
    domain_y = [max(0.0, y_min - pad), y_max + pad]

    sumbu_x = alt.X(
        "Date:T",
        title=None,
        axis=alt.Axis(
            grid=False,
            format="%d/%m/%y",
            labelColor=ABU,
            tickColor=GARIS,
            domainColor=GARIS,
            labelFontSize=11,
            tickCount=7,
        ),
    )
    sumbu_y = alt.Y(
        "Harga:Q",
        title="Harga penutupan (Rp)",
        scale=alt.Scale(domain=domain_y, nice=False),
        axis=alt.Axis(
            labelExpr="replace(format(datum.value, ',.0f'), ',', '.')",
            gridColor="#EEF2F6",
            gridDash=[3, 3],
            domain=False,
            ticks=False,
            labelColor=ABU,
            titleColor=ABU,
            titleFontSize=11,
            labelFontSize=11,
            titlePadding=10,
        ),
    )

    # Area halus di bawah harga aktual
    area_aktual = alt.Chart(riwayat).mark_area(
        opacity=0.07,
        color=TINTA,
        line=False,
    ).encode(
        x=sumbu_x,
        y=alt.Y("Harga:Q", scale=alt.Scale(domain=domain_y, nice=False)),
        y2=alt.datum(domain_y[0]),
    )

    # Pita rentang kemungkinan 80% + tepi halus
    pita = alt.Chart(kurva).mark_area(
        color=BIRU,
        opacity=0.14,
    ).encode(
        x=sumbu_x,
        y=alt.Y("bawah:Q", scale=alt.Scale(domain=domain_y, nice=False)),
        y2="atas:Q",
    )
    tepi_atas = alt.Chart(kurva).mark_line(
        color=BIRU_TERANG,
        strokeDash=[3, 3],
        strokeWidth=1,
        opacity=0.6,
    ).encode(x=sumbu_x, y=alt.Y("atas:Q", scale=alt.Scale(domain=domain_y, nice=False)))
    tepi_bawah = alt.Chart(kurva).mark_line(
        color=BIRU_TERANG,
        strokeDash=[3, 3],
        strokeWidth=1,
        opacity=0.6,
    ).encode(x=sumbu_x, y=alt.Y("bawah:Q", scale=alt.Scale(domain=domain_y, nice=False)))

    # Garis vertikal pemisah batas data aktual vs prediksi
    df_batas = pd.DataFrame({"Date": [terakhir], "Label": ["Batas data"]})
    garis_batas = alt.Chart(df_batas).mark_rule(
        color="#94A3B8",
        strokeDash=[4, 4],
        strokeWidth=1.2,
    ).encode(x="Date:T")

    # Garis utama aktual & prediksi
    lini = alt.Chart(garis).mark_line(strokeWidth=2.2).encode(
        x=sumbu_x,
        y=sumbu_y,
        color=alt.Color(
            "Seri:N",
            scale=alt.Scale(domain=["Harga aktual", "Prediksi"], range=[TINTA, BIRU]),
            legend=alt.Legend(
                orient="top",
                direction="horizontal",
                title=None,
                symbolType="stroke",
                symbolStrokeWidth=3,
                labelFontSize=12,
                labelColor=TINTA,
            ),
        ),
    )

    # Interaksi hover dengan crosshair vertikal
    dekat = alt.selection_point(nearest=True, on="pointerover", fields=["Date"], empty=False)
    crosshair = alt.Chart(garis).mark_rule(
        color="#CBD5E1",
        strokeWidth=1,
    ).encode(
        x="Date:T",
        opacity=alt.condition(dekat, alt.value(1), alt.value(0)),
    ).add_params(dekat)

    titik = alt.Chart(garis).mark_point(size=75, filled=True, stroke="#FFFFFF", strokeWidth=1.5).encode(
        x=sumbu_x,
        y=sumbu_y,
        color=alt.Color("Seri:N", legend=None),
        opacity=alt.condition(dekat, alt.value(1), alt.value(0)),
        tooltip=[
            alt.Tooltip("Seri:N", title="Seri"),
            alt.Tooltip("Date:T", title="Tanggal", format="%d/%m/%Y"),
            alt.Tooltip("Harga:Q", title="Harga (Rp)", format=",.0f"),
        ],
    )

    chart = (
        area_aktual
        + pita
        + tepi_atas
        + tepi_bawah
        + garis_batas
        + lini
        + crosshair
        + titik
    ).properties(height=420).configure_view(stroke=None)
    return chart


# --- Sidebar pengaturan ---
with st.sidebar:
    st.markdown(f"### :material/tune: Pengaturan")
    terbaru = st.toggle(
        "Pakai data terbaru",
        value=True,
        help="Mengambil harga penutupan terakhir dari Yahoo Finance (BBCA.JK). Jika mati, dipakai data proyek.",
    )
    df = muat_data()
    pakai_live = False
    if terbaru:
        try:
            df = muat_data_terbaru()
            pakai_live = True
        except Exception:
            st.warning("Data terbaru tidak bisa diambil. Aplikasi memakai data proyek.")

    terakhir = df["Date"].iloc[-1]
    pilihan = pl.tanggal_berikutnya(terakhir, pl.MAKS_HORIZON)

    # Kunci memuat tanggal data, supaya batas kalender ikut berubah saat data diganti.
    target = st.date_input(
        "Prediksi sampai tanggal",
        value=pilihan[9].date(),
        min_value=pilihan[0].date(),
        max_value=pilihan[-1].date(),
        format="DD/MM/YYYY",
        key=f"target_{terakhir:%Y%m%d}",
    )

    st.divider()
    st.caption(
        f"**Sumber aktif:** {'Yahoo Finance (Live)' if pakai_live else 'Dataset Proyek'}\n\n"
        f"**Data sampai:** {tanggal_id(terakhir)}\n\n"
        f"**Batas prediksi:** {pl.MAKS_HORIZON} hari kerja (libur bursa tidak diperhitungkan)."
    )
    st.info(
        "Bukan saran investasi. Lihat tab **Kinerja model** untuk perbandingan dengan baseline naive.",
        icon=":material/info:",
    )

# --- Kalkulasi utama ---
horizon = int((pilihan <= pd.Timestamp(target)).sum())
ramalan = hitung_ramalan(df, horizon)
akhir = ramalan.iloc[-1]
harga_kini = float(df["Close"].iloc[-1])
harga_sebelum = float(df["Close"].iloc[-2]) if len(df) > 1 else harga_kini
delta_harian = (harga_kini / harga_sebelum - 1) * 100
delta_pred = (akhir["prediksi"] / harga_kini - 1) * 100
selisih_rp = akhir["prediksi"] - harga_kini
lebar_rentang = akhir["atas"] - akhir["bawah"]

# --- Hero Header ---
badge_sumber = (
    '<span class="bbca-badge bbca-badge-live">LIVE · YAHOO FINANCE</span>'
    if pakai_live
    else '<span class="bbca-badge bbca-badge-muted">DATA PROYEK</span>'
)
st.markdown(
    f"""
    <div class="bbca-hero">
        <div class="bbca-title-wrap">
            <div class="bbca-ticker-row">
                <span class="bbca-badge">IDX: BBCA</span>
                {badge_sumber}
            </div>
            <h1 class="bbca-title">Prediksi Harga Penutupan Saham BBCA</h1>
            <p class="bbca-subtitle">Pilih tanggal target untuk melihat perkiraan harga penutupan dan rentang kemungkinan 80% berbasis simulasi Random Forest.</p>
        </div>
        <div class="bbca-meta">
            <div>Terakhir diperbarui</div>
            <div><strong>{tanggal_id(terakhir)}</strong></div>
            <div>Datascape Academy 2026</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if akhir["Date"].date() != target:
    st.info(
        f"Tanggal yang dipilih jatuh di akhir pekan. Ditampilkan prediksi untuk hari kerja sebelumnya: **{tanggal_id(akhir['Date'])}**.",
        icon=":material/calendar_today:",
    )

# --- KPI Cards (4 kolom seimbang dengan sparkline) ---
k1, k2, k3, k4 = st.container(key="kpi").columns(4)
spark_30 = df["Close"].tail(30).tolist()
k1.metric(
    label=f"Harga terakhir ({tanggal_id(terakhir)})",
    value=rupiah(harga_kini),
    delta=f"{persen(delta_harian)} (1 hari)",
    border=True,
    chart_data=spark_30,
    chart_type="line",
    height="stretch",
)
k2.metric(
    label=f"Prediksi {tanggal_id(akhir['Date'])}",
    value=rupiah(akhir["prediksi"]),
    delta=f"{persen(delta_pred)} ({'+' if selisih_rp >= 0 else '-'}{rupiah(abs(selisih_rp))})",
    border=True,
    height="stretch",
)
k3.metric(
    label="Rentang kemungkinan (80%)",
    value=f"{rupiah(akhir['bawah'])} – {rupiah(akhir['atas'])[2:]}",
    delta=f"Lebar ± {rupiah(lebar_rentang / 2)}",
    delta_color="off",
    delta_arrow="off",
    border=True,
    height="stretch",
)
k4.metric(
    label="Horizon prediksi",
    value=f"{horizon} hari kerja",
    delta="500 jalur simulasi",
    delta_color="off",
    delta_arrow="off",
    border=True,
    height="stretch",
)

st.write("")

# --- Kartu Grafik Utama dengan Pemilih Rentang di Header ---
with st.container(border=True):
    ch_left, ch_right = st.container(key="kepala_grafik").columns([1.4, 1], vertical_alignment="center")
    with ch_left:
        st.markdown(f"**Pergerakan Historis & Proyeksi Harga BBCA**")
    with ch_right:
        rentang = st.segmented_control(
            "Riwayat yang ditampilkan",
            options=list(RENTANG.keys()),
            default="6 bulan",
            format_func=lambda k: RENTANG_LABEL[k],
            selection_mode="single",
            label_visibility="collapsed",
            key="rentang_grafik",
        )
        if rentang is None:
            rentang = "6 bulan"

    grafik = buat_grafik_ramalan(df, ramalan, terakhir, harga_kini, rentang)
    st.altair_chart(grafik, width="stretch")
    st.caption(
        "Area biru muda menampilkan rentang 80% jalur simulasi (persentil ke-10 hingga ke-90). "
        "Garis vertikal putus-putus menandai batas akhir data aktual. Makin jauh tanggal target, makin lebar rentangnya."
    )

st.write("")

# --- Tabs Detail ---
tab_tabel, tab_kinerja, tab_metode = st.tabs([
    ":material/table_chart: Tabel prediksi",
    ":material/analytics: Kinerja model",
    ":material/menu_book: Cara kerja",
])

with tab_tabel:
    with st.container(border=True):
        t_head_l, t_head_r = st.columns([3, 1], vertical_alignment="center")
        with t_head_l:
            st.markdown(f"**Proyeksi harian hingga {tanggal_id(akhir['Date'])} ({horizon} hari kerja)**")
        with t_head_r:
            st.download_button(
                "Unduh CSV",
                ramalan.round({"bawah": 2, "prediksi": 2, "atas": 2}).to_csv(index=False),
                "prediksi_bbca.csv",
                "text/csv",
                icon=":material/download:",
                width="stretch",
            )

        tabel = pd.DataFrame({
            "Hari ke-": range(1, len(ramalan) + 1),
            "Tanggal": ramalan["Date"].dt.strftime("%d/%m/%Y"),
            "Prediksi": ramalan["prediksi"].map(rupiah),
            "Perubahan vs terakhir": ((ramalan["prediksi"] / harga_kini - 1) * 100).map(persen),
            "Batas bawah (10%)": ramalan["bawah"].map(rupiah),
            "Batas atas (90%)": ramalan["atas"].map(rupiah),
        })
        st.dataframe(tabel, hide_index=True, width="stretch")

with tab_kinerja:
    st.warning(
        "Model ini belum lebih akurat daripada tebakan sederhana \"harga besok sama dengan harga hari ini\" "
        "(baseline naive). Gunakan sebagai bahan belajar, bukan dasar jual beli saham.",
        icon=":material/warning:",
    )

    eval_df = pd.read_csv(FOLDER / "day3_hasil_evaluasi.csv")
    mundur = pd.read_csv(FOLDER / "day4_uji_mundur.csv")

    with st.container(border=True):
        st.markdown("**Evaluasi 1 hari ke depan (data uji)**")
        e_tbl, e_cht = st.columns([1.35, 1], vertical_alignment="center")
        with e_tbl:
            st.dataframe(
                eval_df.round(3),
                hide_index=True,
                width="stretch",
            )
        with e_cht:
            bar_mae = alt.Chart(eval_df).mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5, size=44).encode(
                x=alt.X("Model:N", title=None, axis=alt.Axis(labelAngle=0, labelColor=TINTA, domainColor=GARIS)),
                y=alt.Y("MAE (Rp):Q", title="MAE (Rp)", scale=alt.Scale(zero=False, padding=0.25),
                        axis=alt.Axis(gridColor="#EEF2F6", labelColor=ABU, titleColor=ABU)),
                color=alt.condition(
                    alt.datum.Model == "Random Forest",
                    alt.value(BIRU),
                    alt.value("#94A3B8"),
                ),
                tooltip=["Model:N", alt.Tooltip("MAE (Rp):Q", format=".2f")],
            ).properties(height=210, title=alt.Title("Perbandingan MAE (makin kecil makin baik)", fontSize=12, color=ABU)).configure_view(stroke=None)
            st.altair_chart(bar_mae, width="stretch")

    st.write("")

    with st.container(border=True):
        st.markdown("**Uji mundur multi-hari (data uji)**")
        m_tbl, m_cht = st.columns([1.15, 1.2], vertical_alignment="center")
        with m_tbl:
            st.dataframe(
                mundur[mundur["horizon"].isin([1, 5, 10, 20])].round(1).rename(columns={
                    "horizon": "Hari ke depan",
                    "jumlah_uji": "Jumlah uji",
                    "cakupan rentang 80% (%)": "Masuk rentang 80% (%)",
                }),
                hide_index=True,
                width="stretch",
            )
        with m_cht:
            mundur_long = mundur.melt(
                id_vars=["horizon"],
                value_vars=["MAE model (Rp)", "MAE baseline (Rp)"],
                var_name="Seri",
                value_name="MAE",
            )
            line_mae = alt.Chart(mundur_long).mark_line(strokeWidth=2.2, point=True).encode(
                x=alt.X("horizon:Q", title="Horizon (hari kerja)", axis=alt.Axis(grid=False, labelColor=ABU, titleColor=ABU)),
                y=alt.Y("MAE:Q", title="MAE (Rp)", axis=alt.Axis(gridColor="#EEF2F6", labelColor=ABU, titleColor=ABU)),
                color=alt.Color(
                    "Seri:N",
                    scale=alt.Scale(domain=["MAE model (Rp)", "MAE baseline (Rp)"], range=[BIRU, "#64748B"]),
                    legend=alt.Legend(orient="top-left", title=None),
                ),
                tooltip=["horizon:Q", "Seri:N", alt.Tooltip("MAE:Q", format=".1f")],
            ).properties(height=230).configure_view(stroke=None)
            st.altair_chart(line_mae, width="stretch")

        st.caption(
            f"Rentang 80% rata-rata hanya memuat **{mundur['cakupan rentang 80% (%)'].mean():.0f}%** harga sebenarnya "
            "di data uji, jadi risiko aslinya lebih besar daripada yang digambarkan."
        )

with tab_metode:
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            """
            <div class="step-card">
                <div class="step-num">1</div>
                <p class="step-title">Ekstraksi 21 fitur teknikal</p>
                <p class="step-desc">Model Random Forest membaca return beberapa hari terakhir, rasio harga terhadap rata-rata bergerak (MA5/20/50), volatilitas, RSI-14, rentang harian, perubahan volume, rezim tren, dan hari perdagangan.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="step-card">
                <div class="step-num">2</div>
                <p class="step-title">Estimasi return harian</p>
                <p class="step-desc">Model memperkirakan persentase return hari kerja berikutnya (bukan harga absolut secara langsung), lalu mengonversinya kembali ke harga penutupan rupiah.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.write("")
    c3, c4 = st.columns(2)
    with c3:
        st.markdown(
            """
            <div class="step-card">
                <div class="step-num">3</div>
                <p class="step-title">500 jalur simulasi Monte Carlo</p>
                <p class="step-desc">Untuk horizon lebih dari 1 hari, langkah prediksi diulang pada 500 jalur berbeda. Setiap langkah menambahkan kejutan acak (residual) yang diambil dari pergerakan nyata 250 hari terakhir.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            """
            <div class="step-card">
                <div class="step-num">4</div>
                <p class="step-title">Nilai tengah &amp; rentang 80%</p>
                <p class="step-desc">Garis prediksi adalah median (persentil ke-50) dari 500 jalur tersebut, sedangkan area biru muda membatasi persentil ke-10 hingga ke-90 sebagai rentang ketidakpastian.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")
    st.caption("Sumber data: Yahoo Finance (BBCA.JK), harga penutupan yang sudah disesuaikan dengan stock split.")

# --- Footer ---
st.markdown(
    """
    <div class="bbca-footer">
        <span>Prediksi Harga Penutupan BBCA · Proyek Akhir Datascape Academy 2026</span>
        <span>Hanya untuk tujuan edukasi — bukan rekomendasi investasi.</span>
    </div>
    """,
    unsafe_allow_html=True,
)
