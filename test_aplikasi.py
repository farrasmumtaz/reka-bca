"""Uji singkat: pytest test_aplikasi.py"""
import datetime as dt

import joblib
import numpy as np
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import pipeline as pl


@pytest.fixture(autouse=True)
def tanpa_cache():
    st.cache_data.clear()


def data():
    return pl.bersihkan(pd.read_csv("bbca_raw.csv", parse_dates=["Date"]))


def test_ramalan_wajar():
    r = pl.ramal(joblib.load("model_bbca.joblib"), data(), 30)
    assert len(r) == 30 and r["Date"].dt.day_of_week.max() <= 4
    assert (r["bawah"] < r["prediksi"]).all() and (r["prediksi"] < r["atas"]).all()
    lebar = r["atas"] - r["bawah"]
    assert lebar.iloc[-1] > lebar.iloc[0]


def test_fitur_tidak_mengintip_masa_depan():
    df = data()
    penuh, potong = pl.tabel_fitur(df), pl.tabel_fitur(df.iloc[:-100])
    np.testing.assert_allclose(penuh[pl.FITUR].iloc[:len(potong)], potong[pl.FITUR])


def test_bawaan_memakai_data_terbaru(monkeypatch):
    import yfinance
    baru = pd.read_csv("bbca_raw.csv", parse_dates=["Date"])
    baris = baru.iloc[[-1]].assign(Date=pd.Timestamp("2026-12-01"))
    baru = pd.concat([baru, baris]).set_index("Date")
    monkeypatch.setattr(yfinance, "download", lambda *a, **k: baru)
    at = AppTest.from_file("app.py", default_timeout=60).run()
    assert not at.exception and not at.sidebar.warning
    assert "1 Des 2026" in at.metric[0].label


def test_aplikasi_dan_input_tanggal(monkeypatch):
    import yfinance
    monkeypatch.setattr(yfinance, "download", lambda *a, **k: pd.DataFrame())
    at = AppTest.from_file("app.py", default_timeout=60).run()
    at.toggle[0].set_value(False).run()
    assert not at.exception
    awal = at.metric[1].value
    at.date_input[0].set_value(dt.date(2027, 1, 11)).run()
    assert not at.exception and "11 Jan 2027" in at.metric[1].label
    assert at.metric[2].value and awal.startswith("Rp")
    at.date_input[0].set_value(dt.date(2026, 12, 5)).run()      # Sabtu
    assert not at.exception and "4 Des 2026" in at.metric[1].label and at.info


def test_data_terbaru_gagal_tetap_jalan(monkeypatch):
    import yfinance
    def gagal(*a, **k):
        raise ConnectionError
    monkeypatch.setattr(yfinance, "download", gagal)
    at = AppTest.from_file("app.py", default_timeout=60).run()
    assert not at.exception and at.sidebar.warning
    assert "30 Nov 2026" in at.metric[0].label
