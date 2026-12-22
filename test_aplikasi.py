"""Uji otomatis aplikasi RekaBCA v2 (skema 25 fitur, horizon maks 20 hari, BEI Rp25, fallback).

Jalankan:
    pytest aplikasi/test_aplikasi.py
atau:
    python aplikasi/test_aplikasi.py
"""
from pathlib import Path
import sys
import types

import joblib
import numpy as np
import pandas as pd

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import pipeline as pl


def _muat_data():
    df = pl.bersihkan(pd.read_csv(APP_DIR / "bbca_raw.csv", parse_dates=["Date"]))
    ext = pl.muat_cache_eksternal()
    bundel = joblib.load(APP_DIR / "model_bbca.joblib")
    return df, ext, bundel


def test_ramalan_wajar_1_dan_20_hari():
    df, ext, bundel = _muat_data()
    for h in (1, 20):
        r = pl.ramal(bundel, df, h, ext_df=ext)
        assert len(r) == h
        assert not r.isna().any().any()
        assert r["Date"].dt.day_of_week.max() <= 4
        assert (r["bawah"] <= r["prediksi"]).all() and (r["prediksi"] <= r["atas"]).all()
        assert ((r["prediksi"] % 25) == 0).all()
        assert "prediksi_kontinu" in r.columns
    r20 = pl.ramal(bundel, df, 20, ext_df=ext)
    lebar = r20["atas"] - r20["bawah"]
    assert lebar.iloc[-1] > lebar.iloc[0]


def test_horizon_lebih_dari_20_ditolak():
    df, ext, bundel = _muat_data()
    try:
        pl.ramal(bundel, df, 21, ext_df=ext)
        raise AssertionError("horizon=21 seharusnya memunculkan ValueError")
    except ValueError:
        pass


def test_libur_bei_dilewati():
    tgl = pl.tanggal_berikutnya("2026-12-22", 10)
    tgl_str = set(tgl.strftime("%Y-%m-%d"))
    assert "2026-12-25" not in tgl_str, "Natal 25/12/2026 harus dilewati!"
    assert "2027-01-01" not in tgl_str, "Tahun Baru 01/01/2027 harus dilewati!"
    assert len(tgl) == 10


def test_fitur_25_tidak_mengintip_masa_depan():
    assert len(pl.FITUR) == 25
    df, ext, _ = _muat_data()
    penuh = pl.tabel_fitur(df, ext_df=ext)
    potong = pl.tabel_fitur(df.iloc[:-100], ext_df=ext)
    np.testing.assert_allclose(
        penuh[pl.FITUR].iloc[:len(potong)].to_numpy(float),
        potong[pl.FITUR].to_numpy(float),
        equal_nan=True,
    )


def test_fallback_ticker_eksternal():
    df, ext, bundel = _muat_data()
    prev_yf = sys.modules.get("yfinance")
    fake_yf = types.SimpleNamespace()

    def mock_download(ticker, *a, **k):
        if ticker == "^JKSE":
            raise ConnectionError("simulasi gagal ^JKSE")
        s = ext[["Date", ticker]].dropna().set_index("Date").rename(columns={ticker: "Close"})
        return s

    fake_yf.download = mock_download
    sys.modules["yfinance"] = fake_yf
    try:
        ext_fb, status_fb = pl.muat_data_eksternal(
            tanggal_bbca_akhir=df["Date"].iloc[-1], gunakan_live=True
        )
    finally:
        if prev_yf is None:
            sys.modules.pop("yfinance", None)
        else:
            sys.modules["yfinance"] = prev_yf

    assert status_fb["fallback_aktif"] is True
    assert "^JKSE" in status_fb["ticker_gagal"]
    r_fb = pl.ramal(bundel, df, 5, ext_df=ext_fb)
    assert len(r_fb) == 5 and not r_fb.isna().any().any()


def test_aplikasi_app_test():
    from streamlit.testing.v1 import AppTest

    app_path = str(APP_DIR / "app.py")
    at = AppTest.from_file(app_path, default_timeout=60).run()
    assert not at.exception, f"AppTest exception: {at.exception}"
    # Matikan toggle live untuk uji jalur data lokal & pastikan tidak ada exception
    if len(at.toggle) > 0:
        at.toggle[0].set_value(False).run()
        assert not at.exception, f"AppTest local toggle exception: {at.exception}"


if __name__ == "__main__":
    for fn in (
        test_ramalan_wajar_1_dan_20_hari,
        test_horizon_lebih_dari_20_ditolak,
        test_libur_bei_dilewati,
        test_fitur_25_tidak_mengintip_masa_depan,
        test_fallback_ticker_eksternal,
        test_aplikasi_app_test,
    ):
        fn()
        print(f"PASS: {fn.__name__}")
    print("SEMUA TEST LULUS (6/6)")
