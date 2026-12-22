"""Eksperimen upgrade model prediksi harga penutupan saham BBCA.JK (RekaBCA v2).

Aturan keamanan:
- Tidak menimpa aplikasi/model_bbca.joblib, aplikasi/pipeline.py, aplikasi/app.py, atau notebook asli.
- Disiplin anti-leakage ketat:
  - Split kronologis tanpa shuffle.
  - Winsorizer dan StandardScaler di-fit HANYA pada data latih di tiap fold/split (di dalam Pipeline).
  - Data eksternal digabungkan dengan ffill() saja (tanpa bfill()).
  - Parameter shrinkage & blending dicari dari prediksi out-of-fold (OOF) TimeSeriesSplit pada data latih saja.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
ROOT = Path(__file__).parent
BBCA_CSV = ROOT / "bbca_raw.csv"
EXT_CACHE = ROOT / "cache_eksternal_v2.csv"
OUT_CSV = ROOT / "hasil_eksperimen_v2.csv"

HARI = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat"]
FITUR_LAMA = [
    "ret_1d", "ret_lag1", "ret_lag2", "ret_lag3", "ret_lag5",
    "close_ma5_ratio", "close_ma20_ratio", "close_ma50_ratio",
    "vol_10", "vol_20", "rsi_14", "hl_range", "volume_chg",
    "hari_Jumat", "hari_Kamis", "hari_Rabu", "hari_Selasa", "hari_Senin",
    "rezim_tren_Bearish", "rezim_tren_Bullish", "kuartal",
]
NUMERIK_LAMA = FITUR_LAMA[:13]
WINSOR_LAMA = ["volume_chg", "ret_1d", "ret_lag1", "ret_lag2", "ret_lag3", "ret_lag5"]

FITUR_B1 = NUMERIK_LAMA + ["ret_5d", "ret_20d", "vol_ratio", "close_pos_20d", "vol_zscore_20"]
WINSOR_B1 = WINSOR_LAMA + ["ret_5d", "ret_20d", "vol_ratio", "vol_zscore_20"]

FITUR_EXT = [
    "ihsg_ret_1d", "ihsg_ret_5d", "bbca_minus_ihsg",
    "peer_ret_1d", "bbca_vs_peer",
    "usdidr_ret_1d", "usdidr_ret_5d",
]
FITUR_B2 = FITUR_B1 + FITUR_EXT
WINSOR_B2 = WINSOR_B1 + FITUR_EXT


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
            hi = self.upper_[c]
            df[c] = df[c].clip(lo, hi)
        return df


class VolScaledRegressor(BaseEstimator, RegressorMixin):
    """Wrapper untuk melatih regressor pada target = target_ret / vol_20."""

    def __init__(self, estimator, vol_col: str = "vol_20"):
        self.estimator = estimator
        self.vol_col = vol_col

    def fit(self, X, y):
        vol = np.clip(np.asarray(X[self.vol_col], dtype=float), 1e-6, None)
        y_scaled = np.asarray(y, dtype=float) / vol
        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(X, y_scaled)
        return self

    def predict(self, X):
        vol = np.clip(np.asarray(X[self.vol_col], dtype=float), 1e-6, None)
        return self.estimator_.predict(X) * vol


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
    return np.round(arr / step) * step


def bersihkan_bbca(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"]).dt.tz_localize(None)
    df = df[(df["Date"] >= "2020-01-02") & (df["Date"] <= "2026-11-30")]
    df = df.sort_values("Date").drop_duplicates("Date").reset_index(drop=True)
    harga = ["Open", "High", "Low", "Close"]
    df[harga] = df[harga].ffill()
    df = df[(df["Volume"].fillna(0) > 0) & (df[harga] > 0).all(axis=1)]
    return df.reset_index(drop=True)


def buat_fitur_lengkap(df: pd.DataFrame, ext_df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Hitung fitur lama (21), fitur Batch 1 (18), dan opsional fitur eksternal Batch 2 (+7)."""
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

    # Fitur lama (kategorikal/kalender)
    dow = d["Date"].dt.day_of_week
    for i, nama in enumerate(HARI):
        d[f"hari_{nama}"] = (dow == i).astype(int)
    d["rezim_tren_Bearish"] = (close <= ma50).astype(int)
    d["rezim_tren_Bullish"] = (close > ma50).astype(int)
    d["kuartal"] = d["Date"].dt.quarter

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

    if ext_df is not None:
        ext = ext_df.copy()
        ext["Date"] = pd.to_datetime(ext["Date"]).dt.tz_localize(None)
        ext = ext.sort_values("Date").drop_duplicates("Date").set_index("Date")
        # Gabungkan hanya dengan ffill() (DILARANG bfill())
        aligned = ext.reindex(d["Date"]).ffill()
        ihsg = aligned["^JKSE"].to_numpy(float)
        bbri = aligned["BBRI.JK"].to_numpy(float)
        bmri = aligned["BMRI.JK"].to_numpy(float)
        bbni = aligned["BBNI.JK"].to_numpy(float)
        usdidr = aligned["IDR=X"].to_numpy(float)

        ihsg_s = pd.Series(ihsg, index=d.index)
        d["ihsg_ret_1d"] = ihsg_s.pct_change()
        d["ihsg_ret_5d"] = ihsg_s / ihsg_s.shift(5) - 1.0
        d["bbca_minus_ihsg"] = d["ret_1d"] - d["ihsg_ret_1d"]

        peer_r = pd.DataFrame({
            "bbri": pd.Series(bbri, index=d.index).pct_change(),
            "bmri": pd.Series(bmri, index=d.index).pct_change(),
            "bbni": pd.Series(bbni, index=d.index).pct_change(),
        }).mean(axis=1)
        d["peer_ret_1d"] = peer_r
        d["bbca_vs_peer"] = d["ret_1d"] - d["peer_ret_1d"]

        fx_s = pd.Series(usdidr, index=d.index)
        d["usdidr_ret_1d"] = fx_s.pct_change()
        d["usdidr_ret_5d"] = fx_s / fx_s.shift(5) - 1.0

    d["target_ret"] = close.shift(-1) / close - 1.0
    d["next_close"] = close.shift(-1)
    return d


def evaluasi_prediksi(nama: str, batch: str, close_t: np.ndarray, y_true_ret: np.ndarray,
                      y_pred_ret: np.ndarray, alpha: float = 1.0) -> dict:
    y_pred_adj = y_pred_ret * alpha
    y_true_price = close_t * (1.0 + y_true_ret)
    y_pred_price = close_t * (1.0 + y_pred_adj)
    y_pred_bei = bulatkan_fraksi_bei(y_pred_price)

    mae = mean_absolute_error(y_true_price, y_pred_price)
    mae_bei = mean_absolute_error(y_true_price, y_pred_bei)
    rmse = float(np.sqrt(mean_squared_error(y_true_price, y_pred_price)))
    mape = float(np.mean(np.abs((y_true_price - y_pred_price) / y_true_price)) * 100.0)
    r2_harga = r2_score(y_true_price, y_pred_price)
    r2_ret = r2_score(y_true_ret, y_pred_adj)

    mask = y_true_ret != 0
    if mask.sum() > 0:
        yt_dir = (y_true_ret[mask] > 0).astype(int)
        yp_dir = (y_pred_adj[mask] > 0).astype(int)
        acc = accuracy_score(yt_dir, yp_dir) * 100.0
        f1 = f1_score(yt_dir, yp_dir, average="macro", zero_division=0)
        bal_acc = balanced_accuracy_score(yt_dir, yp_dir) * 100.0
        if np.std(y_pred_adj[mask]) > 1e-12:
            auc = roc_auc_score(yt_dir, y_pred_adj[mask])
        else:
            auc = 0.5
    else:
        acc, f1, bal_acc, auc = np.nan, np.nan, np.nan, np.nan

    return {
        "Batch": batch,
        "Model": nama,
        "MAE_Rp": mae,
        "MAE_BEI_Rp": mae_bei,
        "RMSE_Rp": rmse,
        "MAPE_pct": mape,
        "R2_harga": r2_harga,
        "R2_return": r2_ret,
        "Akurasi_arah_pct": acc,
        "F1_macro": f1,
        "Balanced_acc_pct": bal_acc,
        "ROC_AUC": auc,
        "Shrinkage_alpha": alpha,
    }


def make_pipeline(estimator, winsor_cols: list[str], use_scaler: bool = True) -> Pipeline:
    steps = [("winsor", Winsorizer(winsor_cols))]
    if use_scaler:
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", estimator))
    return Pipeline(steps)


def oof_predictions(estimator, X: pd.DataFrame, y: np.ndarray, tscv: TimeSeriesSplit) -> tuple[np.ndarray, np.ndarray]:
    """Kembalikan prediksi out-of-fold pada seluruh validation fold di data latih."""
    preds, trues = [], []
    for tr_idx, va_idx in tscv.split(X):
        m = clone(estimator)
        m.fit(X.iloc[tr_idx], y[tr_idx])
        preds.append(m.predict(X.iloc[va_idx]))
        trues.append(y[va_idx])
    return np.concatenate(preds), np.concatenate(trues)


def cari_alpha_shrinkage(y_oof_pred: np.ndarray, y_oof_true: np.ndarray) -> float:
    alphas = [0.0, 0.25, 0.5, 0.75, 1.0]
    best_a, best_mae = 1.0, np.inf
    for a in alphas:
        mae = mean_absolute_error(y_oof_true, a * y_oof_pred)
        if mae < best_mae - 1e-12:
            best_mae = mae
            best_a = a
    return best_a


def jalankan_suite_batch(batch_label: str, train_df: pd.DataFrame, test_df: pd.DataFrame,
                         feat_cols: list[str], winsor_cols: list[str], tscv: TimeSeriesSplit):
    X_train, y_train = train_df[feat_cols], train_df["target_ret"].to_numpy(float)
    X_test, y_test = test_df[feat_cols], test_df["target_ret"].to_numpy(float)
    close_test = test_df["Close"].to_numpy(float)

    hasil_rows = []
    fitted = {}
    oof_preds = {}
    y_oof_true_ref = None

    kandidat = [
        (
            "RF_abs_error",
            make_pipeline(RandomForestRegressor(n_estimators=200, criterion="absolute_error",
                                                max_features="sqrt", random_state=SEED, n_jobs=-1),
                          winsor_cols, use_scaler=True),
            {"model__max_depth": [3, 5], "model__min_samples_leaf": [5, 15, 25]},
        ),
        (
            "GB_huber",
            make_pipeline(GradientBoostingRegressor(loss="huber", subsample=0.8, random_state=SEED),
                          winsor_cols, use_scaler=True),
            {"model__n_estimators": [100, 200], "model__learning_rate": [0.03, 0.05], "model__max_depth": [2, 3]},
        ),
        (
            "Ridge",
            make_pipeline(Ridge(), winsor_cols, use_scaler=True),
            {"model__alpha": [0.1, 1.0, 10.0, 100.0, 1000.0]},
        ),
        (
            "Huber",
            make_pipeline(HuberRegressor(max_iter=1000), winsor_cols, use_scaler=True),
            {"model__alpha": [0.001, 0.01, 0.1, 1.0, 10.0], "model__epsilon": [1.15, 1.35]},
        ),
    ]

    for nama, pipe, grid in kandidat:
        gs = GridSearchCV(pipe, grid, cv=tscv, scoring="neg_mean_absolute_error", n_jobs=-1, refit=True)
        gs.fit(X_train, y_train)
        best_est = gs.best_estimator_
        pred_test = best_est.predict(X_test)
        row = evaluasi_prediksi(nama, batch_label, close_test, y_test, pred_test, alpha=1.0)
        row["CV_MAE_ret"] = float(-gs.best_score_)
        row["Best_params"] = str(gs.best_params_)
        hasil_rows.append(row)
        fitted[nama] = best_est

        oof_p, oof_t = oof_predictions(best_est, X_train, y_train, tscv)
        oof_preds[nama] = oof_p
        y_oof_true_ref = oof_t

        print(f"  [{batch_label}] {nama:<14} | CV MAE ret={-gs.best_score_:.6f} | Test MAE=Rp{row['MAE_Rp']:.2f} | R2_ret={row['R2_return']:.4f} | Acc={row['Akurasi_arah_pct']:.2f}%")

    # Uji target volatility-scaled return pada Ridge & Huber (linear) dan GB_huber (tree)
    for nama in ["Ridge", "Huber", "GB_huber"]:
        base_pipe = clone(fitted[nama])
        vs_model = VolScaledRegressor(base_pipe, vol_col="vol_20")
        vs_model.fit(X_train, y_train)
        pred_vs = vs_model.predict(X_test)
        row_vs = evaluasi_prediksi(f"{nama}_volscaled", batch_label, close_test, y_test, pred_vs, alpha=1.0)
        row_vs["CV_MAE_ret"] = np.nan
        row_vs["Best_params"] = "vol_scaled_target"
        hasil_rows.append(row_vs)
        print(f"  [{batch_label}] {nama + '_volscaled':<14} | Test MAE=Rp{row_vs['MAE_Rp']:.2f} | R2_ret={row_vs['R2_return']:.4f}")

    # Shrinkage ke nol pada model linear terbaik & tree terbaik
    best_lin = min(["Ridge", "Huber"], key=lambda n: next(r["CV_MAE_ret"] for r in hasil_rows if r["Model"] == n))
    best_tree = min(["RF_abs_error", "GB_huber"], key=lambda n: next(r["CV_MAE_ret"] for r in hasil_rows if r["Model"] == n))

    for tag, nama in [("best_linear", best_lin), ("best_tree", best_tree)]:
        alpha = cari_alpha_shrinkage(oof_preds[nama], y_oof_true_ref)
        pred_test = fitted[nama].predict(X_test)
        row_sh = evaluasi_prediksi(f"{nama}_shrink", batch_label, close_test, y_test, pred_test, alpha=alpha)
        row_sh["CV_MAE_ret"] = float(mean_absolute_error(y_oof_true_ref, alpha * oof_preds[nama]))
        row_sh["Best_params"] = f"alpha={alpha}"
        hasil_rows.append(row_sh)
        print(f"  [{batch_label}] {nama + '_shrink':<14} | alpha={alpha:.2f} | Test MAE=Rp{row_sh['MAE_Rp']:.2f}")

    # Blending sederhana linear terbaik + tree terbaik (cari bobot w pada OOF)
    ws = [0.0, 0.25, 0.5, 0.75, 1.0]
    best_w, best_w_mae = 0.5, np.inf
    for w in ws:
        blend_oof = w * oof_preds[best_lin] + (1.0 - w) * oof_preds[best_tree]
        m_mae = mean_absolute_error(y_oof_true_ref, blend_oof)
        if m_mae < best_w_mae - 1e-12:
            best_w_mae = m_mae
            best_w = w
    blend_test = best_w * fitted[best_lin].predict(X_test) + (1.0 - best_w) * fitted[best_tree].predict(X_test)
    blend_alpha = cari_alpha_shrinkage(
        best_w * oof_preds[best_lin] + (1.0 - best_w) * oof_preds[best_tree],
        y_oof_true_ref,
    )
    row_bl = evaluasi_prediksi(
        f"Blend_{best_lin}+{best_tree}", batch_label, close_test, y_test, blend_test, alpha=blend_alpha
    )
    row_bl["CV_MAE_ret"] = float(best_w_mae)
    row_bl["Best_params"] = f"w_lin={best_w}, alpha={blend_alpha}"
    hasil_rows.append(row_bl)
    print(f"  [{batch_label}] Blend ({best_lin}/{best_tree}) w={best_w}, alpha={blend_alpha} | Test MAE=Rp{row_bl['MAE_Rp']:.2f}")

    return hasil_rows, fitted, best_lin, best_tree


def walk_forward_eval(df_feat: pd.DataFrame, feat_cols: list[str], estimator) -> pd.DataFrame:
    """Expanding-window walk-forward pada 5 potongan ~6 bulan dari 2024 s.d. 2026."""
    windows = [
        ("2024-H1", "2024-01-01", "2024-06-30"),
        ("2024-H2", "2024-07-01", "2024-12-31"),
        ("2025-H1", "2025-01-01", "2025-06-30"),
        ("2025-H2", "2025-07-01", "2025-12-31"),
        ("2026-FY", "2026-01-01", "2026-11-30"),
    ]
    rows = []
    for label, start, end in windows:
        tr = df_feat[df_feat["Date"] < start]
        te = df_feat[(df_feat["Date"] >= start) & (df_feat["Date"] <= end)]
        if len(tr) < 200 or len(te) < 20:
            continue
        m = clone(estimator)
        m.fit(tr[feat_cols], tr["target_ret"].to_numpy(float))
        y_pred_ret = m.predict(te[feat_cols])
        close_t = te["Close"].to_numpy(float)
        y_true_price = close_t * (1.0 + te["target_ret"].to_numpy(float))
        y_pred_price = close_t * (1.0 + y_pred_ret)
        mae_model = mean_absolute_error(y_true_price, y_pred_price)
        mae_naive = mean_absolute_error(y_true_price, close_t)
        rows.append({
            "Periode": label,
            "Jumlah_hari": len(te),
            "MAE_Naive_Rp": mae_naive,
            "MAE_Model_Rp": mae_model,
            "Selisih_Rp": mae_model - mae_naive,
            "Menang": "Ya" if mae_model < mae_naive else "Tidak",
        })
    return pd.DataFrame(rows)


def kalibrasi_interval_80(df_feat: pd.DataFrame, feat_cols: list[str], estimator,
                          split_idx: int, n_jalur: int = 300, seed: int = SEED) -> pd.DataFrame:
    """Bandingkan cakupan rentang 80% (persentil 10-90) residual polos vs volatility-scaled."""
    rng = np.random.default_rng(seed)
    tr = df_feat.iloc[:split_idx]
    m = clone(estimator)
    m.fit(tr[feat_cols], tr["target_ret"].to_numpy(float))

    # Prediksi satu langkah untuk seluruh baris uji (untuk residual historis 250 hari terakhir)
    all_pred_ret = m.predict(df_feat[feat_cols])
    all_true_ret = df_feat["target_ret"].to_numpy(float)
    all_close = df_feat["Close"].to_numpy(float)
    all_vol20 = np.clip(df_feat["vol_20"].to_numpy(float), 1e-6, None)

    horizons = [1, 5, 10, 15, 20]
    origins = list(range(split_idx, len(df_feat) - 21, 5))

    stats = {h: {"raw_in": 0, "vs_in": 0, "n": 0} for h in horizons}
    for orig in origins:
        hist_start = max(0, orig - 250)
        res_raw = all_true_ret[hist_start:orig] - all_pred_ret[hist_start:orig]
        res_raw = res_raw - res_raw.mean()

        z_hist = (all_true_ret[hist_start:orig] - all_pred_ret[hist_start:orig]) / all_vol20[hist_start:orig]
        z_hist = z_hist - z_hist.mean()
        vol_now = all_vol20[orig]

        # Simulasi multi-hari cepat (fixed drift = prediksi hari asal, kejutan bootstrap)
        idx_raw = rng.integers(0, len(res_raw), size=(n_jalur, 20))
        idx_vs = rng.integers(0, len(z_hist), size=(n_jalur, 20))
        drift = float(all_pred_ret[orig])

        shocks_raw = res_raw[idx_raw]
        shocks_vs = z_hist[idx_vs] * vol_now

        paths_raw = all_close[orig] * np.cumprod(1.0 + drift + shocks_raw, axis=1)
        paths_vs = all_close[orig] * np.cumprod(1.0 + drift + shocks_vs, axis=1)

        for h in horizons:
            y_act = all_close[orig + h]
            lo_r, hi_r = np.quantile(paths_raw[:, h - 1], [0.1, 0.9])
            lo_v, hi_v = np.quantile(paths_vs[:, h - 1], [0.1, 0.9])
            stats[h]["n"] += 1
            if lo_r <= y_act <= hi_r:
                stats[h]["raw_in"] += 1
            if lo_v <= y_act <= hi_v:
                stats[h]["vs_in"] += 1

    rows = []
    for h in horizons:
        n = stats[h]["n"]
        rows.append({
            "Horizon": h,
            "Jumlah_uji": n,
            "Cakupan_polos_pct": 100.0 * stats[h]["raw_in"] / max(n, 1),
            "Cakupan_volscaled_pct": 100.0 * stats[h]["vs_in"] / max(n, 1),
        })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-ext", action="store_true", help="Lewati Batch 2 eksternal")
    args = parser.parse_args()

    print("=== 1. MEMUAT & MEMBERSIHKAN DATA ===")
    bbca = bersihkan_bbca(pd.read_csv(BBCA_CSV, parse_dates=["Date"]))
    print(f"BBCA bersih: {len(bbca):,} baris | {bbca['Date'].min().date()} s.d. {bbca['Date'].max().date()}")

    ext_df = None
    if not args.no_ext and EXT_CACHE.exists():
        ext_df = pd.read_csv(EXT_CACHE, parse_dates=["Date"])
        print(f"Cache eksternal: {len(ext_df):,} baris | {ext_df['Date'].min().date()} s.d. {ext_df['Date'].max().date()}")

    df_all = buat_fitur_lengkap(bbca, ext_df=ext_df)
    df_valid_b1 = df_all.dropna(subset=FITUR_LAMA + FITUR_B1 + ["target_ret"]).reset_index(drop=True)
    split_idx = int(len(df_valid_b1) * 0.8)
    train_b1 = df_valid_b1.iloc[:split_idx].reset_index(drop=True)
    test_b1 = df_valid_b1.iloc[split_idx:].reset_index(drop=True)
    print(f"Split Batch 1: train={len(train_b1):,} ({train_b1['Date'].min().date()}..{train_b1['Date'].max().date()}) | "
          f"test={len(test_b1):,} ({test_b1['Date'].min().date()}..{test_b1['Date'].max().date()})")

    tscv = TimeSeriesSplit(n_splits=5)
    semua_hasil = []

    # Baseline naive
    y_test_b1 = test_b1["target_ret"].to_numpy(float)
    close_test_b1 = test_b1["Close"].to_numpy(float)
    naive_row = evaluasi_prediksi("Baseline_naive", "Baseline", close_test_b1, y_test_b1, np.zeros_like(y_test_b1))
    naive_row["CV_MAE_ret"] = float(mean_absolute_error(train_b1["target_ret"], np.zeros(len(train_b1))))
    naive_row["Best_params"] = "return=0"
    semua_hasil.append(naive_row)
    print(f"\n[Baseline] Naive | Test MAE=Rp{naive_row['MAE_Rp']:.2f} | MAE BEI=Rp{naive_row['MAE_BEI_Rp']:.2f} | R2_ret={naive_row['R2_return']:.4f}")

    # Reproduksi RF lama (21 fitur)
    rf_lama_pipe = make_pipeline(
        RandomForestRegressor(n_estimators=300, max_features="sqrt", random_state=SEED, n_jobs=-1),
        WINSOR_LAMA, use_scaler=True,
    )
    gs_lama = GridSearchCV(
        rf_lama_pipe,
        {"model__max_depth": [3, 5, 8], "model__min_samples_leaf": [5, 20]},
        cv=tscv, scoring="neg_mean_absolute_error", n_jobs=-1, refit=True,
    )
    gs_lama.fit(train_b1[FITUR_LAMA], train_b1["target_ret"].to_numpy(float))
    pred_lama = gs_lama.predict(test_b1[FITUR_LAMA])
    row_lama = evaluasi_prediksi("RF_lama_21fitur", "Baseline", close_test_b1, y_test_b1, pred_lama)
    row_lama["CV_MAE_ret"] = float(-gs_lama.best_score_)
    row_lama["Best_params"] = str(gs_lama.best_params_)
    semua_hasil.append(row_lama)
    print(f"[Baseline] RF_lama_21fitur | CV MAE ret={-gs_lama.best_score_:.6f} | Test MAE=Rp{row_lama['MAE_Rp']:.2f} | params={gs_lama.best_params_}")

    print("\n=== 2. BATCH 1 (FITUR INTERNAL: PRUNED + ENGINEERED) ===")
    rows_b1, fitted_b1, best_lin_b1, best_tree_b1 = jalankan_suite_batch(
        "Batch1", train_b1, test_b1, FITUR_B1, WINSOR_B1, tscv
    )
    semua_hasil.extend(rows_b1)

    best_model_name = best_lin_b1
    best_model_est = fitted_b1[best_lin_b1]
    best_feat_cols = FITUR_B1
    df_eval_b3 = df_valid_b1
    split_b3 = split_idx

    if ext_df is not None:
        print("\n=== 3. BATCH 2 (BATCH 1 + FITUR EKSTERNAL YFINANCE) ===")
        df_valid_b2 = df_all.dropna(subset=FITUR_B2 + ["target_ret"]).reset_index(drop=True)
        # Samakan tanggal test split dengan Batch 1 jika memungkinkan
        test_start_date = test_b1["Date"].min()
        train_b2 = df_valid_b2[df_valid_b2["Date"] < test_start_date].reset_index(drop=True)
        test_b2 = df_valid_b2[df_valid_b2["Date"] >= test_start_date].reset_index(drop=True)
        print(f"Batch 2 valid: {len(df_valid_b2):,} baris | {df_valid_b2['Date'].min().date()}..{df_valid_b2['Date'].max().date()} | "
              f"train={len(train_b2):,} test={len(test_b2):,}")
        rows_b2, fitted_b2, best_lin_b2, best_tree_b2 = jalankan_suite_batch(
            "Batch1+Batch2", train_b2, test_b2, FITUR_B2, WINSOR_B2, tscv
        )
        semua_hasil.extend(rows_b2)

        # Pilih model terbaik menurut CV MAE (return) antara Batch 1 vs Batch 2
        kandidat_cv = [r for r in (rows_b1 + rows_b2) if pd.notna(r.get("CV_MAE_ret")) and r["Model"] in {"RF_abs_error", "GB_huber", "Ridge", "Huber"}]
        terbaik_cv = min(kandidat_cv, key=lambda r: r["CV_MAE_ret"])
        print(f"\nModel CV terbaik keseluruhan: [{terbaik_cv['Batch']}] {terbaik_cv['Model']} (CV MAE ret={terbaik_cv['CV_MAE_ret']:.6f})")
        if terbaik_cv["Batch"] == "Batch1+Batch2":
            best_model_name = f"B2_{terbaik_cv['Model']}"
            best_model_est = fitted_b2[terbaik_cv["Model"]]
            best_feat_cols = FITUR_B2
            df_eval_b3 = df_valid_b2
            split_b3 = len(train_b2)
        else:
            best_model_name = f"B1_{terbaik_cv['Model']}"
            best_model_est = fitted_b1[terbaik_cv["Model"]]

    # Feature importance / koefisien top 10
    print(f"\n=== FITUR PALING BERPENGARUH ({best_model_name}) ===")
    inner = best_model_est.named_steps["model"]
    if hasattr(inner, "coef_"):
        imp = pd.Series(np.abs(inner.coef_), index=best_feat_cols).sort_values(ascending=False)
    elif hasattr(inner, "feature_importances_"):
        imp = pd.Series(inner.feature_importances_, index=best_feat_cols).sort_values(ascending=False)
    else:
        imp = pd.Series(dtype=float)
    print(imp.head(10).round(6).to_string())

    print("\n=== 4. BATCH 3A: WALK-FORWARD EVALUATION (EXPANDING WINDOW) ===")
    wf_df = walk_forward_eval(df_eval_b3, best_feat_cols, best_model_est)
    print(wf_df.to_string(index=False))

    print("\n=== 4. BATCH 3B: KALIBRASI INTERVAL 80% (POLOS VS VOL-SCALED) ===")
    cal_df = kalibrasi_interval_80(df_eval_b3, best_feat_cols, best_model_est, split_b3)
    print(cal_df.round(2).to_string(index=False))
    print(f"Rata-rata cakupan polos      : {cal_df['Cakupan_polos_pct'].mean():.2f}%")
    print(f"Rata-rata cakupan vol-scaled : {cal_df['Cakupan_volscaled_pct'].mean():.2f}%")

    res_df = pd.DataFrame(semua_hasil)
    res_df.to_csv(OUT_CSV, index=False)
    wf_df.to_csv(ROOT / "hasil_walkforward_v2.csv", index=False)
    cal_df.to_csv(ROOT / "hasil_kalibrasi_v2.csv", index=False)
    print(f"\nSelesai! Disimpan ke {OUT_CSV.name}, hasil_walkforward_v2.csv, dan hasil_kalibrasi_v2.csv")


if __name__ == "__main__":
    main()
