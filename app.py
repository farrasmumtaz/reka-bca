"""Aplikasi prediksi harga penutupan BBCA v2 (RekaBCA — Datascape Academy 2026).

Menggabungkan redesign UI modern (commit 1d4861b) dengan model v2 (25 fitur,
fraksi harga BEI, filter libur BEI 2026-2027, dan fallback 6 ticker).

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
    page_title="Prediksi Harga BBCA (RekaBCA v2)",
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


def rupiah_desimal(x):
    return "Rp" + f"{x:,.2f}".replace(",", "_").replace(".", ",").replace("_", ".")


def persen(x):
    return f"{x:+.2f}%".replace(".", ",")


def tanggal_id(t):
    t = pd.Timestamp(t)
    bulan = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]
    return f"{t.day} {bulan[t.month - 1]} {t.year}"


def _cari_csv(nama: str) -> Path:
    for base in (FOLDER, FOLDER.parent):
        p = base / nama
        if p.exists():
            return p
    return FOLDER / nama


@st.cache_resource
def muat_model():
    return joblib.load(FOLDER / "model_bbca.joblib")


@st.cache_data
def muat_data_lokal():
    df = pl.bersihkan(pd.read_csv(FOLDER / "bbca_raw.csv", parse_dates=["Date"]))
    ext = pl.muat_cache_eksternal()
    status = {"fallback_aktif": False, "ticker_gagal": [], "pesan": "Memakai data proyek dan cache eksternal lokal."}
    return df, ext, status


@st.cache_data(ttl=3600, show_spinner="Mengambil data 6 ticker dari Yahoo Finance...")
def muat_data_terbaru():
    return pl.muat_data_terbaru_lengkap(start="2020-01-01")


@st.cache_data(show_spinner="Menghitung prediksi...")
def hitung_ramalan(df, ext, horizon):
    return pl.ramal(muat_model(), df, horizon, ext_df=ext)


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
    kurva = pd.concat([sambung, ramalan[["Date", "bawah", "prediksi", "atas"]]], ignore_index=True)
    garis = pd.concat([
        riwayat,
        kurva[["Date", "prediksi"]].rename(columns={"prediksi": "Harga"}).assign(Seri="Prediksi"),
    ], ignore_index=True)

    semua_harga = pd.concat([riwayat["Harga"], kurva["bawah"], kurva["atas"]], ignore_index=True)
    y_min, y_max = float(semua_harga.min()), float(semua_harga.max())
    pad = max((y_max - y_min) * 0.08, 50.0)
    domain_y = [max(0.0, y_min - pad), y_max + pad]

    sumbu_x = alt.X(
        "Date:T",
        title=None,
        axis=alt.Axis(
            grid=False, format="%d/%m/%y", labelColor=ABU,
            tickColor=GARIS, domainColor=GARIS, labelFontSize=11, tickCount=7,
        ),
    )
    sumbu_y = alt.Y(
        "Harga:Q",
        title="Harga penutupan (Rp)",
        scale=alt.Scale(domain=domain_y, nice=False),
        axis=alt.Axis(
            labelExpr="replace(format(datum.value, ',.0f'), ',', '.')",
            gridColor="#EEF2F6", gridDash=[3, 3], domain=False, ticks=False,
            labelColor=ABU, titleColor=ABU, titleFontSize=11, labelFontSize=11, titlePadding=10,
        ),
    )

    area_aktual = alt.Chart(riwayat).mark_area(opacity=0.07, color=TINTA, line=False).encode(
        x=sumbu_x,
        y=alt.Y("Harga:Q", scale=alt.Scale(domain=domain_y, nice=False)),
        y2=alt.datum(domain_y[0]),
    )
    pita = alt.Chart(kurva).mark_area(color=BIRU, opacity=0.16).encode(
        x=sumbu_x,
        y=alt.Y("bawah:Q", scale=alt.Scale(domain=domain_y, nice=False)),
        y2="atas:Q",
    )
    lini = alt.Chart(garis).mark_line(strokeWidth=2.3).encode(
        x=sumbu_x,
        y=sumbu_y,
        color=alt.Color(
            "Seri:N",
            scale=alt.Scale(domain=["Harga aktual", "Prediksi"], range=[TINTA, BIRU]),
            legend=alt.Legend(orient="top-left", title=None, symbolType="stroke", labelFontSize=12, labelColor=TINTA),
        ),
    )
    dekat = alt.selection_point(nearest=True, on="pointerover", fields=["Date"], empty=False)
    aturan = alt.Chart(garis).mark_rule(color="#94A3B8", strokeDash=[4, 4], strokeWidth=1).encode(
        x=sumbu_x,
        opacity=alt.condition(dekat, alt.value(0.8), alt.value(0)),
    ).add_params(dekat)
    titik = alt.Chart(garis).mark_point(size=75, filled=True, stroke="#FFFFFF", strokeWidth=2).encode(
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
    return (area_aktual + pita + lini + aturan + titik).properties(height=420).configure_view(stroke=None)


bundel = muat_model()
tgl_latih = bundel.get("tanggal_latih_terakhir", "2026-11-30")

with st.sidebar:
    st.markdown(f"<h3 style='margin:0 0 0.2rem 0; color:{TINTA};'>Pengaturan</h3>", unsafe_allow_html=True)
    st.caption("Sesuaikan sumber data dan horizon prediksi.")
    st.divider()

    terbaru = st.toggle(
        "Pakai data terbaru (Yahoo Finance)",
        value=True,
        help="Mengambil BBCA.JK, ^JKSE, BBRI.JK, BMRI.JK, BBNI.JK, dan IDR=X dengan fallback otomatis ke cache lokal.",
    )
    df, ext, status_data = muat_data_lokal()
    sumber_label = "Data proyek"
    if terbaru:
        try:
            df, ext, status_data = muat_data_terbaru()
            sumber_label = "Live Yahoo Finance" if not status_data.get("fallback_aktif") else "Live (Fallback Cache)"
        except Exception as exc:
            sumber_label = "Data proyek (fallback)"
            status_data = {
                "fallback_aktif": True,
                "ticker_gagal": ["BBCA.JK"] + pl.TICKER_EKSTERNAL,
                "pesan": f"Data terbaru gagal diunduh ({type(exc).__name__}: {exc}). Memakai data proyek dan cache lokal.",
            }

    terakhir = df["Date"].iloc[-1]
    pilihan = pl.tanggal_berikutnya(terakhir, pl.MAKS_HORIZON)
    target = st.date_input(
        "Prediksi sampai tanggal",
        value=pilihan[min(9, len(pilihan) - 1)].date(),
        min_value=pilihan[0].date(),
        max_value=pilihan[-1].date(),
        format="DD/MM/YYYY",
        key=f"target_{terakhir:%Y%m%d}",
    )

    st.divider()
    st.caption(f"**Sumber:** {sumber_label}")
    st.caption(f"**Data terakhir:** {tanggal_id(terakhir)}")
    st.caption(f"**Model dilatih hingga:** {tanggal_id(tgl_latih)}")
    st.caption(f"**Versi model:** `{bundel.get('versi_model', 'v2')}` (25 fitur)")
    st.caption(f"Horizon maksimal: {pl.MAKS_HORIZON} hari kerja (melewati akhir pekan & hari libur BEI 2026–2027).")
    if status_data.get("fallback_aktif"):
        st.warning(status_data.get("pesan", "Fallback cache eksternal aktif."))
    st.caption("Disclaimer: alat ini khusus untuk riset dan edukasi, bukan saran investasi.")

horizon = int((pilihan <= pd.Timestamp(target)).sum())
ramalan = hitung_ramalan(df, ext, horizon)
akhir, harga_kini = ramalan.iloc[-1], float(df["Close"].iloc[-1])

# --- Hero Header ---
badge_cls = "bbca-badge-live" if (terbaru and not status_data.get("fallback_aktif")) else "bbca-badge-muted"
st.markdown(
    f"""
    <div class="bbca-hero">
        <div class="bbca-title-wrap">
            <div class="bbca-ticker-row">
                <span class="bbca-badge">IDX: BBCA.JK</span>
                <span class="bbca-badge {badge_cls}">{sumber_label}</span>
                <span class="bbca-badge bbca-badge-muted">Model v2 · 25 Fitur</span>
            </div>
            <h1 class="bbca-title">Prediksi Harga Penutupan BBCA</h1>
            <p class="bbca-subtitle">Estimasi fraksi harga BEI dan rentang kemungkinan 80% hingga 20 hari kerja ke depan.</p>
        </div>
        <div class="bbca-meta">
            <div>Data terakhir: <strong>{tanggal_id(terakhir)}</strong></div>
            <div>Model dilatih: <strong>{tanggal_id(tgl_latih)}</strong></div>
            <div>Horizon: <strong>{horizon} hari bursa</strong></div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if status_data.get("fallback_aktif"):
    st.warning(f"Mode fallback cache aktif — {status_data.get('pesan', '')}")
if akhir["Date"].date() != target:
    st.info(f"Tanggal yang dipilih jatuh di akhir pekan atau hari libur BEI. Ditampilkan prediksi untuk {tanggal_id(akhir['Date'])}.")

# --- KPI Cards ---
with st.container(key="kpi"):
    k1, k2, k3 = st.columns([1, 1, 1.35])
    with k1:
        st.metric(f"Harga terakhir ({tanggal_id(terakhir)})", rupiah(harga_kini))
    with k2:
        st.metric(
            f"Prediksi BEI {tanggal_id(akhir['Date'])}",
            rupiah(akhir["prediksi"]),
            persen((akhir["prediksi"] / harga_kini - 1) * 100),
        )
        st.caption(f"Estimasi kontinu model: {rupiah_desimal(akhir['prediksi_kontinu'])}")
    with k3:
        st.metric("Rentang kemungkinan (80%)", f"{rupiah(akhir['bawah'])} - {rupiah(akhir['atas'])[2:]}")
        st.caption(f"Rentang kontinu: {rupiah_desimal(akhir['bawah_kontinu'])} - {rupiah_desimal(akhir['atas_kontinu'])[2:]}")

st.write("")

# --- Kartu Grafik Utama ---
with st.container(border=True):
    with st.container(key="kepala_grafik"):
        g_left, g_right = st.columns([1.4, 1], vertical_alignment="center")
        with g_left:
            st.markdown(f"<strong style='color:{TINTA}; font-size:1rem;'>Pergerakan Harga & Proyeksi</strong>", unsafe_allow_html=True)
        with g_right:
            rentang = st.segmented_control(
                "Rentang riwayat",
                options=list(RENTANG),
                format_func=lambda k: RENTANG_LABEL[k],
                default="6 bulan",
                label_visibility="collapsed",
            )
            if rentang is None:
                rentang = "6 bulan"

    st.altair_chart(buat_grafik_ramalan(df, ramalan, terakhir, harga_kini, rentang), width="stretch")
    st.caption(
        "Area biru muda: 80% jalur simulasi (residual polos 250 hari terakhir). "
        "Output akhir dibulatkan ke fraksi harga BEI (kelipatan Rp25 untuk harga >= Rp5.000)."
    )

st.write("")

# --- Tabs Detail ---
tab_tabel, tab_eval, tab_metode = st.tabs(["Tabel prediksi", "Transparansi & Evaluasi", "Cara kerja"])

with tab_tabel:
    tabel = ramalan.assign(Tanggal=ramalan["Date"].dt.strftime("%d/%m/%Y"))
    for lama, baru in [
        ("prediksi", "Prediksi (BEI)"),
        ("bawah", "Batas bawah (BEI)"),
        ("atas", "Batas atas (BEI)"),
    ]:
        tabel[baru] = tabel[lama].map(rupiah)
    tabel["Prediksi kontinu"] = tabel["prediksi_kontinu"].map(rupiah_desimal)
    st.dataframe(
        tabel[["Tanggal", "Prediksi (BEI)", "Prediksi kontinu", "Batas bawah (BEI)", "Batas atas (BEI)"]],
        hide_index=True,
        width="stretch",
    )
    st.download_button(
        "Unduh CSV",
        ramalan.round({"bawah_kontinu": 2, "prediksi_kontinu": 2, "atas_kontinu": 2}).to_csv(index=False),
        "prediksi_bbca_v2.csv",
        "text/csv",
    )

with tab_eval:
    st.info(
        "**Catatan jujur:** Model v2 (`RF_abs_error` B1+B2) mengalahkan baseline naive pada test split dan "
        "5/5 periode walk-forward, tetapi **margin keunggulannya tipis** (`-Rp0,84/hari` pada test split). "
        "Pada validasi awal (*out-of-fold*), pencarian *shrinkage* masih memilih `alpha = 0.0`, "
        "yang menandakan sinyal return harian tetap didominasi noise pasar. Gunakan untuk riset/edukasi, bukan saran investasi."
    )

    exp_path = _cari_csv("hasil_eksperimen_v2.csv")
    wf_path = _cari_csv("hasil_walkforward_v2.csv")
    cal_path = _cari_csv("hasil_kalibrasi_v2.csv")

    if exp_path.exists():
        with st.container(border=True):
            st.markdown("**Perbandingan Model Utama (Test Split: 323 Hari)**")
            exp_df = pd.read_csv(exp_path)
            pilihan_utama = exp_df[
                ((exp_df["Batch"] == "Baseline") & (exp_df["Model"].isin(["Baseline_naive", "RF_lama_21fitur"])))
                | ((exp_df["Batch"] == "Batch1+Batch2") & (exp_df["Model"] == "RF_abs_error"))
            ].copy()
            kolom_tampil = [
                "Batch", "Model", "MAE_Rp", "MAE_BEI_Rp", "RMSE_Rp", "MAPE_pct",
                "R2_harga", "R2_return", "Akurasi_arah_pct", "ROC_AUC",
            ]
            st.dataframe(pilihan_utama[kolom_tampil].round(4), hide_index=True, width="stretch")
            st.caption(
                "**Perbedaan R² harga vs R² return:** `R² harga` terlihat tinggi (~0,979) karena level harga saham "
                "sangat berkorelasi dengan harga kemarin. Metrik yang lebih jujur untuk menilai kemampuan prediksi "
                "perubahan harian adalah `R² return` (`-0,0019`), walaupun metrik arah "
                "(`Akurasi arah 57,58%`, `ROC AUC 0,582`) membaik dibanding baseline."
            )

    st.write("")
    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.markdown("**Fitur Terpenting (Model v2)**")
            imp = bundel.get("feature_importances", {})
            if imp:
                imp_df = pd.DataFrame([{"Fitur": k, "Kepentingan": v} for k, v in list(imp.items())[:10]])
                chart_imp = (
                    alt.Chart(imp_df)
                    .mark_bar(color=BIRU, cornerRadiusEnd=4)
                    .encode(
                        x=alt.X("Kepentingan:Q", title="Feature Importance", axis=alt.Axis(gridColor="#EEF2F6", labelColor=ABU)),
                        y=alt.Y("Fitur:N", sort="-x", title=None, axis=alt.Axis(labelColor=TINTA)),
                        tooltip=["Fitur", alt.Tooltip("Kepentingan:Q", format=".4f")],
                    )
                    .properties(height=280)
                    .configure_view(stroke=None)
                )
                st.altair_chart(chart_imp, width="stretch")

    with c2:
        if wf_path.exists():
            with st.container(border=True):
                st.markdown("**Walk-Forward Expanding Window (5/5 Menang)**")
                wf_df = pd.read_csv(wf_path)
                st.dataframe(wf_df.round(2), hide_index=True, width="stretch")
                chart_wf = (
                    alt.Chart(wf_df)
                    .mark_bar(color=BIRU, cornerRadiusEnd=4)
                    .encode(
                        x=alt.X("Periode:N", title=None, axis=alt.Axis(labelColor=TINTA)),
                        y=alt.Y("Selisih_Rp:Q", title="Selisih MAE Model - Naive (Rp)", axis=alt.Axis(gridColor="#EEF2F6", labelColor=ABU)),
                        tooltip=["Periode", "Jumlah_hari", alt.Tooltip("Selisih_Rp:Q", format=".2f"), "Menang"],
                    )
                    .properties(height=180)
                    .configure_view(stroke=None)
                )
                st.altair_chart(chart_wf, width="stretch")

    if cal_path.exists():
        st.write("")
        with st.container(border=True):
            st.markdown("**Kalibrasi Rentang Prediksi 80% (Horizon 1–20 Hari)**")
            cal_df = pd.read_csv(cal_path)
            st.dataframe(cal_df.round(2), hide_index=True, width="stretch")
            st.caption(
                f"Rata-rata cakupan residual polos: **{cal_df['Cakupan_polos_pct'].mean():.2f}%** "
                f"(dipakai di aplikasi karena paling dekat dengan target 80% dan membaik dari ~73% pada versi lama)."
            )

with tab_metode:
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            """
            <div class="step-card">
                <div class="step-num">1</div>
                <p class="step-title">Ekstraksi 25 fitur (internal + eksternal)</p>
                <p class="step-desc">Model membaca 18 fitur harga/volume BBCA serta 7 fitur eksternal (IHSG <code>^JKSE</code>, peer bank <code>BBRI/BMRI/BBNI</code>, dan kurs <code>IDR=X</code>) dengan <em>left-join</em> &amp; <code>ffill()</code> saja.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="step-card">
                <div class="step-num">2</div>
                <p class="step-title">Pipeline RF_abs_error anti-leakage</p>
                <p class="step-desc"><code>Winsorizer</code> dan <code>StandardScaler</code> berada di dalam <code>Pipeline</code> bersama <code>RandomForestRegressor(criterion='absolute_error', max_depth=3, min_samples_leaf=25)</code>.</p>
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
                <p class="step-title">500 jalur simulasi kontinu</p>
                <p class="step-desc">Untuk hari +2 s.d. +20, harga internal tetap kontinu dan return eksternal masa depan diasumsikan netral (<code>0.0</code>), dengan kejutan acak dari pool residual polos 250 hari terakhir.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            """
            <div class="step-card">
                <div class="step-num">4</div>
                <p class="step-title">Fraksi harga BEI &amp; rentang 80%</p>
                <p class="step-desc">Prediksi adalah median (persentil 50) dan pita biru membatasi persentil 10–90. Pembulatan fraksi BEI (kelipatan Rp25 untuk harga &ge; Rp5.000) hanya diterapkan pada output akhir.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.write("")
    st.caption("Sumber data: Yahoo Finance (BBCA.JK, ^JKSE, BBRI.JK, BMRI.JK, BBNI.JK, IDR=X).")

# --- Footer ---
st.markdown(
    """
    <div class="bbca-footer">
        <span>Prediksi Harga Penutupan BBCA (RekaBCA v2) · Proyek Akhir Datascape Academy 2026</span>
        <span>Hanya untuk tujuan riset dan edukasi — bukan rekomendasi investasi.</span>
    </div>
    """,
    unsafe_allow_html=True,
)
