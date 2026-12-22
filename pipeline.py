"""Pipeline prediksi BBCA v2 (Batch1+Batch2 RF_abs_error, 25 fitur).

Fitur:
- 18 fitur internal (pruned + engineered dari harga & volume BBCA)
- 7 fitur eksternal (IHSG, peer banks BBRI/BMRI/BBNI, kurs USD/IDR) dengan fallback cache lokal
- Disiplin anti-leakage: Winsorizer & StandardScaler di dalam Pipeline, ffill() saja (tanpa bfill()).
- Pembulatan fraksi harga BEI hanya di tahap output akhir.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FOLDER = Path(__file__).parent
TICKER_BBCA = "BBCA.JK"
TICKER_EKSTERNAL = ["^JKSE", "BBRI.JK", "BMRI.JK", "BBNI.JK", "IDR=X"]

FITUR_INTERNAL = [
    "ret_1d", "ret_lag1", "ret_lag2", "ret_lag3", "ret_lag5",
    "close_ma5_ratio", "close_ma20_ratio", "close_ma50_ratio",
    "vol_10", "vol_20", "rsi_14", "hl_range", "volume_chg",
    "ret_5d", "ret_20d", "vol_ratio", "close_pos_20d", "vol_zscore_20",
]
FITUR_EKSTERNAL = [
    "ihsg_ret_1d", "ihsg_ret_5d", "bbca_minus_ihsg",
    "peer_ret_1d", "bbca_vs_peer",
    "usdidr_ret_1d", "usdidr_ret_5d",
]
FITUR = FITUR_INTERNAL + FITUR_EKSTERNAL  # 25 fitur
WINSOR = [
    "volume_chg", "ret_1d", "ret_lag1", "ret_lag2", "ret_lag3", "ret_lag5",
    "ret_5d", "ret_20d", "vol_ratio", "vol_zscore_20",
] + FITUR_EKSTERNAL

JENDELA = 60          # panjang jendela harga/volume untuk menghitung fitur (MA 50 + cadangan)
MAKS_HORIZON = 20     # dikunci maksimal 20 hari kerja (sesuai rentang pengujian v2)
VERSI_MODEL = "v2_B1+B2_RF_abs_error"
SEED = 42

# Daftar hari libur nasional & bursa BEI 2026-2027 (tanpa dependensi eksternal)
LIBUR_BEI_2026_2027 = [
    # 2026
    "2026-01-01", "2026-01-16", "2026-02-17", "2026-03-19", "2026-03-20",
    "2026-03-23", "2026-04-03", "2026-05-01", "2026-05-14", "2026-05-27",
    "2026-06-01", "2026-06-16", "2026-08-17", "2026-08-25", "2026-12-25",
    # 2027
    "2027-01-01", "2027-01-05", "2027-02-06", "2027-03-08", "2027-03-09",
    "2027-03-10", "2027-03-26", "2027-05-01", "2027-05-06", "2027-05-16",
    "2027-05-20", "2027-06-01", "2027-06-06", "2027-08-14", "2027-08-17",
    "2027-12-25",
]


class Winsorizer(BaseEstimator, TransformerMixin):
    """Clip kolom tertentu berdasarkan kuantil yang di-fit HANYA pada data latih."""

    def __init__(self, cols: list[str], lower_q: float = 0.01, upper_q: float = 0.99):
        self.cols = cols
        self.lower_q = lower_q
        self.upper_q = upper_q

    def fit(self, X, y=None):
        df = pd.DataFrame(X)
        self.lower_ = {}
        self.upper_ = {}
        for c in self.cols:
            if c in df.columns:
                self.lower_[c] = float(df[c].quantile(self.lower_q))
                self.upper_[c] = float(df[c].quantile(self.upper_q))
        return self

    def transform(self, X):
        df = pd.DataFrame(X).copy()
        for c, lo in self.lower_.items():
            df[c] = df[c].clip(lo, self.upper_[c])
        return df


def bulatkan_fraksi_bei(harga):
    """Pembulatan harga sesuai aturan fraksi harga BEI (post-processing saja)."""
    arr = np.asarray(harga, dtype=float)
    step = np.where(
        arr < 200, 1.0,
        np.where(
            arr < 500, 2.0,
            np.where(
                arr < 2000, 5.0,
                np.where(arr < 5000, 10.0, 25.0),
            ),
        ),
    )
    out = np.round(arr / step) * step
    return float(out) if np.ndim(harga) == 0 else out


def bersihkan(df: pd.DataFrame) -> pd.DataFrame:
    """Buang tanggal ganda, baris kosong, dan baris tanpa volume (TANPA ffill pada BBCA.JK)."""
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"]).dt.tz_localize(None)
    df = df.sort_values("Date").drop_duplicates("Date").reset_index(drop=True)
    harga = ["Open", "High", "Low", "Close"]
    df = df.dropna(subset=harga + ["Volume"])
    df = df[(df["Volume"] > 0) & (df[harga] > 0).all(axis=1)]
    return df.reset_index(drop=True)


def _lokasi_cache_eksternal() -> Path:
    lokal = FOLDER / "cache_eksternal_v2.csv"
    if lokal.exists():
        return lokal
    return FOLDER.parent / "cache_eksternal_v2.csv"


def muat_cache_eksternal() -> pd.DataFrame:
    path = _lokasi_cache_eksternal()
    ext = pd.read_csv(path, parse_dates=["Date"])
    ext["Date"] = pd.to_datetime(ext["Date"]).dt.tz_localize(None)
    return ext.sort_values("Date").drop_duplicates("Date").reset_index(drop=True)


def _unduh_ticker_yahoo(ticker: str, start: str = "2020-01-01", timeout: int = 20) -> pd.DataFrame:
    """Unduh OHLCV harian 1 ticker via yfinance (jika ada) atau Yahoo Finance v8 Chart API."""
    try:
        import yfinance as yf
        try:
            raw = yf.download(
                ticker, start=start, auto_adjust=False, progress=False,
                multi_level_index=False, timeout=timeout,
            )
        except TypeError:
            raw = yf.download(ticker, start=start, auto_adjust=False, progress=False, timeout=timeout)
        if raw is not None and not raw.empty:
            if isinstance(raw.columns, pd.MultiIndex):
                raw.columns = raw.columns.get_level_values(0)
            df = raw.reset_index()
            if "Date" in df.columns:
                df["Date"] = pd.to_datetime(df["Date"]).dt.tz_localize(None)
                return df
    except Exception:
        pass

    import json
    import urllib.parse
    import urllib.request

    period1 = int(pd.Timestamp(start, tz="UTC").timestamp())
    period2 = int((pd.Timestamp.now(tz="UTC") + pd.Timedelta(days=1)).timestamp())
    url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(ticker)}"
        f"?period1={period1}&period2={period2}&interval=1d"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode())
    res = data["chart"]["result"][0]
    ts = pd.to_datetime(res["timestamp"], unit="s", utc=True).tz_convert("Asia/Jakarta").normalize().tz_localize(None)
    q = res["indicators"]["quote"][0]
    df = pd.DataFrame({
        "Date": ts,
        "Open": q["open"],
        "High": q["high"],
        "Low": q["low"],
        "Close": q["close"],
        "Volume": q["volume"],
    })
    return df.drop_duplicates("Date", keep="last").sort_values("Date").reset_index(drop=True)


def muat_data_eksternal(start: str = "2020-01-01", tanggal_bbca_akhir: pd.Timestamp | None = None,
                        gunakan_live: bool = False) -> tuple[pd.DataFrame, dict]:
    """Ambil 5 ticker eksternal secara independen dengan fallback otomatis ke cache_eksternal_v2.csv."""
    cache = muat_cache_eksternal()
    status = {"fallback_aktif": False, "ticker_gagal": [], "pesan": "Data eksternal dari cache proyek."}
    if not gunakan_live:
        return cache, status

    cache_idx = cache.set_index("Date")
    seri = {}
    gagal = []
    detail_error = []
    for t in TICKER_EKSTERNAL:
        try:
            raw = _unduh_ticker_yahoo(t, start=start, timeout=20)
            if raw is None or raw.empty:
                raise ValueError("data kosong")
            s = pd.Series(raw["Close"].to_numpy(float), index=pd.to_datetime(raw["Date"]).dt.tz_localize(None)).dropna()
            if s.empty:
                raise ValueError("kolom Close kosong")
            if tanggal_bbca_akhir is not None:
                selisih = int(np.busday_count(s.index.max().date(), pd.Timestamp(tanggal_bbca_akhir).date()))
                if selisih > 3:
                    raise ValueError(f"tertinggal {selisih} hari kerja")
            seri[t] = s
        except Exception as exc:
            gagal.append(t)
            detail_error.append(f"{t}: {type(exc).__name__} ({exc})")
            if t in cache_idx.columns:
                seri[t] = cache_idx[t]

    if not seri:
        status.update({
            "fallback_aktif": True,
            "ticker_gagal": list(TICKER_EKSTERNAL),
            "pesan": "Semua ticker eksternal gagal diunduh; memakai cache lokal. " + "; ".join(detail_error[:3]),
        })
        return cache, status

    hasil = pd.DataFrame(seri).sort_index()
    hasil.index.name = "Date"
    hasil = hasil.reset_index()

    if gagal:
        status.update({
            "fallback_aktif": True,
            "ticker_gagal": gagal,
            "pesan": f"Fallback cache aktif untuk: {', '.join(gagal)} ({'; '.join(detail_error[:2])}).",
        })
    else:
        status.update({
            "fallback_aktif": False,
            "ticker_gagal": [],
            "pesan": "Semua 5 ticker eksternal berhasil diperbarui dari Yahoo Finance.",
        })
    return hasil, status


def muat_data_terbaru_lengkap(start: str = "2020-01-01") -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Unduh BBCA.JK + 5 ticker eksternal secara independen dengan fallback otomatis."""
    df = _unduh_ticker_yahoo(TICKER_BBCA, start=start, timeout=20)
    kini = pd.Timestamp.now(tz="Asia/Jakarta").tz_localize(None)
    if kini.hour < 17:
        df = df[df["Date"] < kini.normalize()]
    df = bersihkan(df)
    if len(df) < 300:
        raise ValueError("Data BBCA yang diterima tidak lengkap.")

    ext, status = muat_data_eksternal(start=start, tanggal_bbca_akhir=df["Date"].iloc[-1], gunakan_live=True)
    return df, ext, status


def tabel_fitur(df: pd.DataFrame, ext_df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Hitung 25 fitur Batch 1+2 dengan penggabungan ffill() saja (tanpa bfill())."""
    d = df.copy()
    close = d["Close"].astype(float)
    high = d["High"].astype(float)
    low = d["Low"].astype(float)
    vol = d["Volume"].astype(float)

    ret = close.pct_change()
    d["ret_1d"] = ret
    d["ret_lag1"] = ret.shift(1)
    d["ret_lag2"] = ret.shift(2)
    d["ret_lag3"] = ret.shift(3)
    d["ret_lag5"] = ret.shift(5)
    d["close_ma5_ratio"] = close / close.rolling(5).mean()
    d["close_ma20_ratio"] = close / close.rolling(20).mean()
    ma50 = close.rolling(50).mean()
    d["close_ma50_ratio"] = close / ma50
    d["vol_10"] = ret.rolling(10).std(ddof=1)
    d["vol_20"] = ret.rolling(20).std(ddof=1)

    delta = close.diff()
    naik = delta.clip(lower=0).rolling(14).mean()
    turun = (-delta).clip(lower=0).rolling(14).mean()
    d["rsi_14"] = np.where(turun > 0, 100 - 100 / (1 + naik / np.where(turun > 0, turun, 1.0)), 100.0)
    d["hl_range"] = (high - low) / close
    d["volume_chg"] = vol.pct_change()

    # Fitur Batch 1 tambahan
    d["ret_5d"] = close / close.shift(5) - 1.0
    d["ret_20d"] = close / close.shift(20) - 1.0
    d["vol_ratio"] = d["vol_10"] / np.where(d["vol_20"] > 1e-12, d["vol_20"], np.nan)
    roll_low_20 = close.rolling(20).min()
    roll_high_20 = close.rolling(20).max()
    rng_20 = roll_high_20 - roll_low_20
    d["close_pos_20d"] = (close - roll_low_20) / np.where(rng_20 > 1e-12, rng_20, 1.0)
    vol_mean_20 = vol.rolling(20).mean()
    vol_std_20 = vol.rolling(20).std(ddof=1)
    d["vol_zscore_20"] = (vol - vol_mean_20) / np.where(vol_std_20 > 1e-12, vol_std_20, 1.0)

    # Fitur Batch 2 eksternal: wajib left-join mengikuti indeks tanggal hari bursa aktif BBCA.JK
    if ext_df is None:
        ext_df = muat_cache_eksternal()
    ext = ext_df.copy()
    ext["Date"] = pd.to_datetime(ext["Date"]).dt.tz_localize(None)
    ext = ext.sort_values("Date").drop_duplicates("Date").set_index("Date")
    aligned = (
        pd.DataFrame(index=pd.DatetimeIndex(d["Date"]))
        .join(ext[TICKER_EKSTERNAL], how="left")
        .ffill()
    )

    ihsg_s = pd.Series(aligned["^JKSE"].to_numpy(float), index=d.index)
    d["ihsg_ret_1d"] = ihsg_s.pct_change()
    d["ihsg_ret_5d"] = ihsg_s / ihsg_s.shift(5) - 1.0
    d["bbca_minus_ihsg"] = d["ret_1d"] - d["ihsg_ret_1d"]

    peer_r = pd.DataFrame({
        "bbri": pd.Series(aligned["BBRI.JK"].to_numpy(float), index=d.index).pct_change(),
        "bmri": pd.Series(aligned["BMRI.JK"].to_numpy(float), index=d.index).pct_change(),
        "bbni": pd.Series(aligned["BBNI.JK"].to_numpy(float), index=d.index).pct_change(),
    }).mean(axis=1)
    d["peer_ret_1d"] = peer_r
    d["bbca_vs_peer"] = d["ret_1d"] - d["peer_ret_1d"]

    fx_s = pd.Series(aligned["IDR=X"].to_numpy(float), index=d.index)
    d["usdidr_ret_1d"] = fx_s.pct_change()
    d["usdidr_ret_5d"] = fx_s / fx_s.shift(5) - 1.0

    d["target_ret"] = close.shift(-1) / close - 1.0
    return d


def fitur_internal_dari_jendela(tutup: np.ndarray, vol_win: np.ndarray,
                                hl_range: np.ndarray, volume_chg: np.ndarray) -> pd.DataFrame:
    """Hitung 18 fitur internal dari jendela harga (>=50) dan volume (>=20) secara vektorisasi."""
    ret = tutup[:, 1:] / tutup[:, :-1] - 1.0
    akhir = tutup[:, -1]
    delta = np.diff(tutup[:, -15:], axis=1)
    naik = np.clip(delta, 0, None).mean(axis=1)
    turun = np.clip(-delta, 0, None).mean(axis=1)
    rsi = np.where(turun > 0, 100 - 100 / (1 + naik / np.where(turun > 0, turun, 1.0)), 100.0)
    ma50 = tutup[:, -50:].mean(axis=1)
    vol_10 = ret[:, -10:].std(axis=1, ddof=1)
    vol_20 = ret[:, -20:].std(axis=1, ddof=1)
    roll_low_20 = tutup[:, -20:].min(axis=1)
    roll_high_20 = tutup[:, -20:].max(axis=1)
    rng_20 = roll_high_20 - roll_low_20
    vol_mean_20 = vol_win[:, -20:].mean(axis=1)
    vol_std_20 = vol_win[:, -20:].std(axis=1, ddof=1)

    return pd.DataFrame({
        "ret_1d": ret[:, -1],
        "ret_lag1": ret[:, -2],
        "ret_lag2": ret[:, -3],
        "ret_lag3": ret[:, -4],
        "ret_lag5": ret[:, -6],
        "close_ma5_ratio": akhir / tutup[:, -5:].mean(axis=1),
        "close_ma20_ratio": akhir / tutup[:, -20:].mean(axis=1),
        "close_ma50_ratio": akhir / ma50,
        "vol_10": vol_10,
        "vol_20": vol_20,
        "rsi_14": rsi,
        "hl_range": hl_range,
        "volume_chg": volume_chg,
        "ret_5d": akhir / tutup[:, -6] - 1.0,
        "ret_20d": akhir / tutup[:, -21] - 1.0,
        "vol_ratio": vol_10 / np.where(vol_20 > 1e-12, vol_20, 1.0),
        "close_pos_20d": (akhir - roll_low_20) / np.where(rng_20 > 1e-12, rng_20, 1.0),
        "vol_zscore_20": (vol_win[:, -1] - vol_mean_20) / np.where(vol_std_20 > 1e-12, vol_std_20, 1.0),
    })


def latih(fitur: pd.DataFrame, tanggal_latih_terakhir: str = "2026-11-30") -> dict:
    """Latih Pipeline RF_abs_error (25 fitur) dan simpan metadata + pool residual polos 250 hari."""
    d = fitur.dropna(subset=FITUR + ["target_ret"]).reset_index(drop=True)
    pipe = Pipeline([
        ("winsor", Winsorizer(WINSOR)),
        ("scaler", StandardScaler()),
        ("model", RandomForestRegressor(
            n_estimators=200,
            criterion="absolute_error",
            max_depth=3,
            min_samples_leaf=25,
            max_features="sqrt",
            random_state=SEED,
            n_jobs=1,
        )),
    ])
    pipe.fit(d[FITUR], d["target_ret"].to_numpy(float))

    # Pool residual polos 250 hari terakhir (mean=0, cakupan 80% terbaik di evaluasi: 76.72%)
    tail = d.tail(251)
    pred_tail = pipe.predict(tail[FITUR].iloc[:-1])
    sisa = tail["target_ret"].to_numpy(float)[:-1] - pred_tail
    sisa = sisa - sisa.mean()
    kolam_residual = np.column_stack([
        sisa,
        tail["hl_range"].to_numpy(float)[1:],
        tail["volume_chg"].to_numpy(float)[1:],
    ])

    inner = pipe.named_steps["model"]
    importances = dict(sorted(
        {f: float(v) for f, v in zip(FITUR, inner.feature_importances_)}.items(),
        key=lambda kv: kv[1],
        reverse=True,
    ))

    return {
        "model": pipe,
        "fitur": list(FITUR),
        "tanggal_latih_terakhir": tanggal_latih_terakhir,
        "jumlah_data_latih": int(len(d)),
        "kolam_residual": kolam_residual,
        "feature_importances": importances,
        "versi_model": VERSI_MODEL,
        "params": {"n_estimators": 200, "criterion": "absolute_error", "max_depth": 3, "min_samples_leaf": 25},
    }


def tanggal_berikutnya(tanggal, h: int) -> pd.DatetimeIndex:
    """h hari bursa berikutnya, melewati akhir pekan dan hari libur BEI 2026-2027."""
    cbd = pd.tseries.offsets.CustomBusinessDay(holidays=LIBUR_BEI_2026_2027)
    return pd.date_range(start=pd.Timestamp(tanggal) + cbd, periods=h, freq=cbd)


def ramal(bundel: dict, df: pd.DataFrame, horizon: int, ext_df: pd.DataFrame | None = None,
          n_jalur: int = 500, seed: int = SEED) -> pd.DataFrame:
    """Simulasi rekursif multi-hari (1–20 hari kerja).

    - Harga internal di dalam loop tetap kontinu (tanpa pembulatan BEI).
    - Untuk hari +2 s.d. +20, return eksternal masa depan diasumsikan netral (0.0).
    - Pembulatan fraksi harga BEI hanya diterapkan pada output akhir.
    """
    if not 1 <= horizon <= MAKS_HORIZON:
        raise ValueError(f"horizon harus 1 sampai {MAKS_HORIZON}")

    fitur_df = tabel_fitur(df, ext_df=ext_df).dropna(subset=FITUR).reset_index(drop=True)
    if len(fitur_df) < 1:
        raise ValueError("Data tidak cukup untuk menghitung 25 fitur model.")

    model = bundel["model"]
    kolam = np.asarray(bundel["kolam_residual"], dtype=float)
    rng = np.random.default_rng(seed)

    tutup_awal = df["Close"].to_numpy(float)[-JENDELA:]
    vol_awal = df["Volume"].to_numpy(float)[-20:]
    baris_akhir = fitur_df.iloc[-1]

    tutup = np.tile(tutup_awal, (n_jalur, 1))
    vol_win = np.tile(vol_awal, (n_jalur, 1))
    hl = np.full(n_jalur, float(baris_akhir["hl_range"]))
    vol_chg = np.full(n_jalur, float(baris_akhir["volume_chg"]))

    # Fitur eksternal pada t=0 memakai nilai aktual hari terakhir
    ext_t0 = {col: float(baris_akhir[col]) for col in FITUR_EKSTERNAL}

    hasil = np.empty((n_jalur, horizon), dtype=float)
    for t in range(horizon):
        X = fitur_internal_dari_jendela(tutup, vol_win, hl, vol_chg)
        if t == 0:
            for col in FITUR_EKSTERNAL:
                X[col] = ext_t0[col]
        else:
            # Asumsi return eksternal masa depan eksplisit netral (0.0)
            X["ihsg_ret_1d"] = 0.0
            X["ihsg_ret_5d"] = 0.0
            X["peer_ret_1d"] = 0.0
            X["usdidr_ret_1d"] = 0.0
            X["usdidr_ret_5d"] = 0.0
            X["bbca_minus_ihsg"] = X["ret_1d"]
            X["bbca_vs_peer"] = X["ret_1d"]

        pred_ret = model.predict(X[FITUR])
        undian = kolam[rng.integers(len(kolam), size=n_jalur)]
        harga_baru = tutup[:, -1] * (1.0 + pred_ret + undian[:, 0])
        hasil[:, t] = harga_baru

        tutup = np.column_stack([tutup[:, 1:], harga_baru])
        hl = undian[:, 1]
        vol_chg = undian[:, 2]

    q = np.quantile(hasil, [0.1, 0.5, 0.9], axis=0)
    return pd.DataFrame({
        "Date": tanggal_berikutnya(df["Date"].iloc[-1], horizon),
        "bawah": bulatkan_fraksi_bei(q[0]),
        "prediksi": bulatkan_fraksi_bei(q[1]),
        "atas": bulatkan_fraksi_bei(q[2]),
        "bawah_kontinu": q[0],
        "prediksi_kontinu": q[1],
        "atas_kontinu": q[2],
    })
