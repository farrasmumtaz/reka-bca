"""Pipeline prediksi BBCA: pembersihan, fitur, pelatihan, dan ramalan multi-hari.

Rumus fitur sama persis dengan notebook Day 2; kesamaannya diuji di notebook bagian 18.
"""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.preprocessing import StandardScaler

HARI = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat"]
FITUR = ["ret_1d", "ret_lag1", "ret_lag2", "ret_lag3", "ret_lag5",
         "close_ma5_ratio", "close_ma20_ratio", "close_ma50_ratio",
         "vol_10", "vol_20", "rsi_14", "hl_range", "volume_chg",
         "hari_Jumat", "hari_Kamis", "hari_Rabu", "hari_Selasa", "hari_Senin",
         "rezim_tren_Bearish", "rezim_tren_Bullish", "kuartal"]
NUMERIK = FITUR[:13]
WINSOR = ["volume_chg", "ret_1d", "ret_lag1", "ret_lag2", "ret_lag3", "ret_lag5"]
JENDELA = 60          # hari harga yang dibutuhkan untuk menghitung fitur (MA 50 + cadangan)
MAKS_HORIZON = 30     # batas ramalan, dalam hari kerja


def bersihkan(df):
    """Buang tanggal ganda dan baris tanpa volume, isi harga kosong dengan hari sebelumnya."""
    df = df.sort_values("Date").drop_duplicates("Date").reset_index(drop=True)
    harga = ["Open", "High", "Low", "Close"]
    df[harga] = df[harga].ffill()
    df = df[(df["Volume"].fillna(0) > 0) & (df[harga] > 0).all(axis=1)]
    return df.reset_index(drop=True)


def fitur_dari_harga(tutup, tanggal, hl_range, volume_chg):
    """Hitung fitur untuk hari terakhir tiap baris `tutup` (n_baris x minimal 50 harga)."""
    ret = tutup[:, 1:] / tutup[:, :-1] - 1
    akhir = tutup[:, -1]
    delta = np.diff(tutup[:, -15:], axis=1)
    naik = np.clip(delta, 0, None).mean(axis=1)
    turun = np.clip(-delta, 0, None).mean(axis=1)
    # Tanpa satu pun hari turun, RSI didefinisikan 100.
    rsi = np.where(turun > 0, 100 - 100 / (1 + naik / np.where(turun > 0, turun, 1)), 100.0)
    ma50 = tutup[:, -50:].mean(axis=1)
    tanggal = pd.DatetimeIndex(tanggal)
    kolom = {
        "ret_1d": ret[:, -1], "ret_lag1": ret[:, -2], "ret_lag2": ret[:, -3],
        "ret_lag3": ret[:, -4], "ret_lag5": ret[:, -6],
        "close_ma5_ratio": akhir / tutup[:, -5:].mean(axis=1),
        "close_ma20_ratio": akhir / tutup[:, -20:].mean(axis=1),
        "close_ma50_ratio": akhir / ma50,
        "vol_10": ret[:, -10:].std(axis=1, ddof=1), "vol_20": ret[:, -20:].std(axis=1, ddof=1),
        "rsi_14": rsi, "hl_range": hl_range, "volume_chg": volume_chg,
        "rezim_tren_Bearish": (akhir <= ma50).astype(int),
        "rezim_tren_Bullish": (akhir > ma50).astype(int),
        "kuartal": np.asarray(tanggal.quarter),
    }
    for i, nama in enumerate(HARI):
        kolom[f"hari_{nama}"] = (np.asarray(tanggal.day_of_week) == i).astype(int)
    return pd.DataFrame(kolom)[FITUR]


def tabel_fitur(df):
    """Fitur untuk semua hari yang riwayatnya cukup, plus return hari berikutnya sebagai target."""
    tutup = df["Close"].to_numpy(float)
    jendela = np.lib.stride_tricks.sliding_window_view(tutup, 50)
    hl = ((df["High"] - df["Low"]) / df["Close"]).to_numpy()[49:]
    vol = df["Volume"].pct_change().to_numpy()[49:]
    f = fitur_dari_harga(jendela, df["Date"].iloc[49:], hl, vol)
    f.insert(0, "Date", df["Date"].iloc[49:].to_numpy())
    f["Close"] = tutup[49:]
    f["target_ret"] = np.append(tutup[50:] / tutup[49:-1] - 1, np.nan)
    return f


def latih(fitur, model):
    """Winsorizing + scaling + model; semua batas dihitung hanya dari data yang diberikan."""
    d = fitur.dropna(subset=["target_ret"])
    batas = d[WINSOR].quantile([0.01, 0.99])
    X = d[FITUR].copy()
    X[WINSOR] = X[WINSOR].clip(batas.iloc[0], batas.iloc[1], axis=1)
    scaler = StandardScaler().fit(X[NUMERIK])
    X[NUMERIK] = scaler.transform(X[NUMERIK])
    m = clone(model).fit(X, d["target_ret"])
    m.n_jobs = 1
    return {"model": m, "scaler": scaler, "batas": batas}


def prediksi_return(bundel, X):
    X = X[FITUR].copy()
    b = bundel["batas"]
    X[WINSOR] = X[WINSOR].clip(b.iloc[0], b.iloc[1], axis=1)
    X[NUMERIK] = bundel["scaler"].transform(X[NUMERIK])
    return bundel["model"].predict(X)


def kolam_kejutan(bundel, fitur, n=250):
    """Kejutan (return aktual - prediksi) n hari terakhir beserta hl_range dan volume_chg hari itu."""
    d = fitur.tail(n + 1)
    sisa = d["target_ret"].to_numpy()[:-1] - prediksi_return(bundel, d.iloc[:-1])
    sisa = sisa - sisa.mean()      # arah hanya ditentukan model, bukan rata-rata kejutan
    return np.column_stack([sisa, d["hl_range"].to_numpy()[1:], d["volume_chg"].to_numpy()[1:]])


def tanggal_berikutnya(tanggal, h):
    """h hari kerja (Senin-Jumat) setelah `tanggal`. Libur bursa tidak diperhitungkan."""
    return pd.bdate_range(pd.Timestamp(tanggal) + pd.offsets.BDay(1), periods=h)


def simulasi_banyak(bundel, df, fitur, asal, horizon, n_jalur=500, seed=42):
    """Simulasikan jalur harga dari beberapa titik awal sekaligus.

    `asal` berisi nomor baris `fitur`. Hasil: array (len(asal), n_jalur, horizon).
    Tiap langkah: model memprediksi return besok, ditambah satu kejutan acak dari 250 hari
    sebelum titik awal, lalu fitur dihitung ulang dari harga baru dan proses diulang.
    """
    if not 1 <= horizon <= MAKS_HORIZON:
        raise ValueError(f"horizon harus 1 sampai {MAKS_HORIZON}")
    rng = np.random.default_rng(seed)
    harga_semua = df["Close"].to_numpy(float)
    geser = len(df) - len(fitur)      # baris awal df yang tidak punya fitur
    m = len(asal)
    kolam = np.stack([kolam_kejutan(bundel, fitur.iloc[:i + 1]) for i in asal])
    baris = np.repeat(np.arange(m), n_jalur)
    tutup = np.stack([harga_semua[i + geser + 1 - JENDELA:i + geser + 1] for i in asal])[baris]
    hl = fitur["hl_range"].to_numpy()[asal][baris]
    vol = fitur["volume_chg"].to_numpy()[asal][baris]
    mulai = fitur["Date"].to_numpy()[asal].astype("datetime64[D]")
    hasil = np.empty((m * n_jalur, horizon))
    for t in range(horizon):
        hari_ini = mulai if t == 0 else np.busday_offset(mulai, t, roll="backward")
        X = fitur_dari_harga(tutup, hari_ini[baris], hl, vol)
        undian = kolam[baris, rng.integers(kolam.shape[1], size=len(baris))]
        harga = tutup[:, -1] * (1 + prediksi_return(bundel, X) + undian[:, 0])
        hasil[:, t] = harga
        tutup = np.column_stack([tutup[:, 1:], harga])
        hl, vol = undian[:, 1], undian[:, 2]
    return hasil.reshape(m, n_jalur, horizon)


def ramal(bundel, df, horizon, n_jalur=500, seed=42):
    """Tabel ramalan: median jalur dan rentang 80% untuk tiap hari kerja ke depan."""
    fitur = tabel_fitur(df)
    s = simulasi_banyak(bundel, df, fitur, [len(fitur) - 1], horizon, n_jalur, seed)[0]
    q = np.quantile(s, [0.1, 0.5, 0.9], axis=0)
    return pd.DataFrame({"Date": tanggal_berikutnya(df["Date"].iloc[-1], horizon),
                         "bawah": q[0], "prediksi": q[1], "atas": q[2]})


def uji_mundur(bundel, df, fitur, asal, horizon=20, n_jalur=200, seed=42):
    """Bandingkan ramalan dari tiap titik awal dengan harga yang benar-benar terjadi."""
    asal = np.asarray(asal)
    s = simulasi_banyak(bundel, df, fitur, asal, horizon, n_jalur, seed)
    bawah, tengah, atas = np.quantile(s, [0.1, 0.5, 0.9], axis=1)
    tutup = fitur["Close"].to_numpy()
    baris = []
    for h in range(1, horizon + 1):
        ada = asal + h < len(tutup)
        i, y = asal[ada], tutup[asal[ada] + h]
        baris.append({"horizon": h, "jumlah_uji": len(i),
                      "MAE model (Rp)": np.abs(tengah[ada, h - 1] - y).mean(),
                      "MAE baseline (Rp)": np.abs(tutup[i] - y).mean(),
                      "cakupan rentang 80% (%)":
                          100 * ((y >= bawah[ada, h - 1]) & (y <= atas[ada, h - 1])).mean()})
    return pd.DataFrame(baris).set_index("horizon")
