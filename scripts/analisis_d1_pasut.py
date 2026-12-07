#!/usr/bin/env python3
"""
Script 1 (D1): Pengolahan, Analisis Harmonik UTide, & Visualisasi Website Pasang Surut / Muka Laut Stasiun
Wilayah: 3 Stasiun (Padang/Painan, Proksi Terdekat Bengkulu via UHSLC, Selatan Jawa/Cilacap) | Rentang: 2015-01-01 s/d 2024-12-31
Catatan:
- 100% OTOMATIS tanpa perlu file CSV/TXT manual (mencari otomatis stasiun UHSLC aktif terdekat dari Bengkulu
  seperti Enggano / Pelabuhan Ratu / Panjang melalui metadata resmi UHSLC).
- Murni analisis pasang surut & muka laut (referensi Chart Datum LAT = 0.00 m, TANPA Sea Level Anomaly).
- Import `utide`, `requests`, dan `scipy` dilakukan di dalam fungsi pengolahan agar ringan saat di-import oleh website.

Dapat dijalankan langsung:
    python3 analisis_d1_pasut.py
Dan siap di-import / ditempel langsung di website (Streamlit / Dash) maupun Google Colab.
"""

from __future__ import annotations

import io
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_D1_PATH = BASE_DIR / "data_d1_muka_laut_stasiun.json"

START_STR = "2015-01-01 00:00:00"
END_STR = "2024-12-31 23:00:00"

BENGKULU_LAT = -3.91944
BENGKULU_LON = 102.2818

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "text/csv, text/plain, application/json, */*",
}

UHSLC_URLS = {
    "meta": "https://uhslc.soest.hawaii.edu/data/meta.geojson",
    "padang_fd": "https://uhslc.soest.hawaii.edu/data/csv/fast/hourly/h107.csv",
    "cilacap_rqds": "https://uhslc.soest.hawaii.edu/data/csv/rqds/indian/hourly/h162b.csv",
    "cilacap_fd": "https://uhslc.soest.hawaii.edu/data/csv/fast/hourly/h162.csv",
}


def _round_or_none(val: Any, ndigits: int = 4) -> float | None:
    if val is None:
        return None
    f = float(val)
    if np.isnan(f) or np.isinf(f):
        return None
    return round(f, ndigits)


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def _classify_formzahl(f_val: float | None) -> str:
    if f_val is None or np.isnan(f_val):
        return "Tidak diketahui"
    if f_val <= 0.25:
        return "Semidiurnal (Harian Ganda)"
    if f_val <= 1.50:
        return "Campuran Condong ke Harian Ganda"
    if f_val <= 3.00:
        return "Campuran Condong ke Harian Tunggal"
    return "Diurnal (Harian Tunggal)"


def _parse_uhslc_hourly_text(csv_text: str) -> pd.Series:
    df = pd.read_csv(io.StringIO(csv_text), header=None, names=["y", "m", "d", "h", "mm"])
    df["dt"] = pd.to_datetime(dict(year=df["y"], month=df["m"], day=df["d"], hour=df["h"]))
    s = df.set_index("dt")["mm"].sort_index().astype("float64")
    return s.where(s >= -30000.0, np.nan) / 1000.0  # mm -> meter


def _qc_segment_to_msl_zero(s: pd.Series) -> pd.Series:
    """Buang spike > 4 std dan pusatkan terhadap rata-rata segmen sensor (MSL segmen = 0)."""
    mean0 = float(s.mean(skipna=True))
    std0 = float(s.std(skipna=True))
    if np.isnan(std0) or std0 == 0:
        return s - mean0
    s_clean = s.mask((s - mean0).abs() > 4.0 * std0, np.nan)
    return s_clean - float(s_clean.mean(skipna=True))


def _fetch_nearest_uhslc_to_bengkulu(session: Any) -> dict[str, Any] | None:
    """Cari otomatis stasiun UHSLC aktif terdekat dari Bengkulu (misal Enggano / Pelabuhan Ratu / Panjang)."""
    resp = session.get(UHSLC_URLS["meta"], headers=HEADERS, timeout=45)
    resp.raise_for_status()
    meta = resp.json()

    candidates = []
    for feat in meta.get("features", []):
        props = feat.get("properties", {})
        coords = feat.get("geometry", {}).get("coordinates", [])
        if len(coords) < 2:
            continue
        lon, lat = float(coords[0]), float(coords[1])
        uid = props.get("uhslc_id")
        if uid is None:
            continue
        uid = int(uid)
        # Kecualikan Padang (107) dan Cilacap (162), fokus koridor Sumatra Barat - Selat Sunda - Barat Jawa
        if uid in (107, 162):
            continue
        if 96.0 <= lon <= 107.5 and -8.0 <= lat <= 0.5:
            dist = _haversine_km(BENGKULU_LAT, BENGKULU_LON, lat, lon)
            candidates.append(
                {
                    "uhslc_id": uid,
                    "name": str(props.get("name", f"UHSLC {uid}")),
                    "lat": lat,
                    "lon": lon,
                    "dist_km": round(dist, 1),
                }
            )

    candidates.sort(key=lambda c: c["dist_km"])

    for cand in candidates:
        uid = cand["uhslc_id"]
        urls_to_try = [
            ("Fast Delivery", f"https://uhslc.soest.hawaii.edu/data/csv/fast/hourly/h{uid:03d}.csv"),
            ("RQDS (a)", f"https://uhslc.soest.hawaii.edu/data/csv/rqds/indian/hourly/h{uid:03d}a.csv"),
            ("RQDS (b)", f"https://uhslc.soest.hawaii.edu/data/csv/rqds/indian/hourly/h{uid:03d}b.csv"),
        ]
        for label, url in urls_to_try:
            try:
                r = session.get(url, headers=HEADERS, timeout=30)
                if r.status_code != 200 or len(r.text.strip()) < 100:
                    continue
                s_raw = _parse_uhslc_hourly_text(r.text).loc[START_STR:END_STR]
                if s_raw.notna().sum() >= 24 * 30:  # minimal 30 hari data valid di 2015-2024
                    print(
                        f"[D1] Stasiun proksi Bengkulu ditemukan otomatis: {cand['name']} "
                        f"(UHSLC ID {uid}, jarak {cand['dist_km']} km, {label})"
                    )
                    cand["series_msl"] = _qc_segment_to_msl_zero(s_raw)
                    cand["source_label"] = f"UHSLC {label} ID {uid} ({url.split('/')[-1]})"
                    cand["url"] = url
                    return cand
            except Exception:
                continue
    return None


def _analyze_station_hourly(
    key: str,
    name: str,
    region: str,
    lat: float,
    lon: float,
    series_msl_m: pd.Series | None,
    source_label: str,
    reference_note: str,
    sample_month_ym: str = "2021-07",
) -> dict[str, Any]:
    """Lakukan analisis harmonik UTide 2015-2024, konversi Chart Datum LAT=0 m, statistik bulanan/tahunan, & Welch PSD."""
    import utide
    from scipy import signal

    if series_msl_m is None or series_msl_m.notna().sum() < 24 * 30:
        return {
            "key": key,
            "name": name,
            "region": region,
            "lat": lat,
            "lon": lon,
            "available": False,
            "source": source_label,
            "reference_note": reference_note,
            "valid_pct_2015_2024": 0.0,
            "message": f"Data observasi per jam 2015–2024 untuk {name} tidak ditemukan.",
            "datum_m": None,
            "formzahl": None,
            "konstituen": [],
            "tahunan_2015_2024": [],
            "bulanan_2015_2024": [],
            "sample_per_jam": None,
            "spektrum_welch": None,
        }

    full_grid = pd.date_range(START_STR, END_STR, freq="1h")
    s_msl = series_msl_m.reindex(full_grid)
    valid_total = int(s_msl.notna().sum())
    valid_pct = round(100.0 * valid_total / len(full_grid), 2)

    # UTide solve pada seluruh rentang 2015-2024
    t_py = s_msl.index.to_pydatetime()
    coef = utide.solve(t_py, s_msl.to_numpy(dtype="float64"), lat=lat, verbose=False)
    rec = utide.reconstruct(t_py, coef, verbose=False)
    pred_msl = pd.Series(rec["h"], index=s_msl.index, dtype="float64")
    residu_m = s_msl - pred_msl

    # Konstituen & Formzahl
    amp_cm_map = {str(coef["name"][i]): float(coef["A"][i]) * 100.0 for i in range(len(coef["name"]))}
    order = np.argsort(-np.asarray(coef["A"]))
    top15 = [
        {
            "nama": str(coef["name"][i]),
            "amplitudo_cm": round(float(coef["A"][i]) * 100.0, 3),
            "fase_deg": round(float(coef["g"][i]), 2),
            "snr": round(float(coef["SNR"][i]), 2) if "SNR" in coef else None,
            "pe_pct": round(float(coef["PE"][i]), 2) if "PE" in coef else None,
        }
        for i in order[:15]
    ]

    k1 = amp_cm_map.get("K1", 0.0)
    o1 = amp_cm_map.get("O1", 0.0)
    m2 = amp_cm_map.get("M2", 0.0)
    s2 = amp_cm_map.get("S2", 0.0)
    f_val = (k1 + o1) / (m2 + s2) if (m2 + s2) > 0 else np.nan
    formzahl = {
        "F": round(float(f_val), 3) if not np.isnan(f_val) else None,
        "tipe_pasut": _classify_formzahl(float(f_val) if not np.isnan(f_val) else None),
        "K1_cm": round(k1, 3),
        "O1_cm": round(o1, 3),
        "M2_cm": round(m2, 3),
        "S2_cm": round(s2, 3),
    }

    # Datum Pasut berbasis prediksi astronomis 2015-2024 (konversi ke Chart Datum: LAT = 0.000 m)
    lat_msl = float(pred_msl.min())
    hat_msl = float(pred_msl.max())
    sum_major_m = (m2 + s2 + k1 + o1) / 100.0
    sum_semi_m = (m2 + s2) / 100.0

    s_cd = s_msl - lat_msl
    pred_cd = pred_msl - lat_msl

    datum_m = {
        "LAT": 0.0,
        "LLWL": round(max(0.0, -sum_major_m - lat_msl), 3),
        "MLW": round(max(0.0, -sum_semi_m - lat_msl), 3),
        "MSL": round(-lat_msl, 3),
        "MHW": round(sum_semi_m - lat_msl, 3),
        "HHWL": round(sum_major_m - lat_msl, 3),
        "HAT": round(hat_msl - lat_msl, 3),
        "tunggang_pasut_maks_m": round(hat_msl - lat_msl, 3),
        "maks_observasi_m": round(float(s_cd.max(skipna=True)), 3),
        "min_observasi_m": round(float(s_cd.min(skipna=True)), 3),
    }

    # Agregasi tahunan (2015-2024)
    tahunan_records: list[dict[str, Any]] = []
    for yr in range(2015, 2025):
        sub_yr = s_cd[s_cd.index.year == yr]
        vp = round(100.0 * int(sub_yr.notna().sum()) / len(sub_yr), 2)
        if sub_yr.notna().any():
            mx = float(sub_yr.max(skipna=True))
            mn = float(sub_yr.min(skipna=True))
            av = float(sub_yr.mean(skipna=True))
            rg = mx - mn
        else:
            mx = mn = av = rg = None
        tahunan_records.append(
            {
                "tahun": yr,
                "valid_pct": vp,
                "mean_m": _round_or_none(av, 3),
                "max_m": _round_or_none(mx, 3),
                "min_m": _round_or_none(mn, 3),
                "range_m": _round_or_none(rg, 3),
            }
        )

    # Agregasi bulanan (2015-2024)
    m_grp = s_cd.resample("MS")
    bulanan_df = pd.DataFrame(
        {
            "mean_m": m_grp.mean(),
            "max_m": m_grp.max(),
            "min_m": m_grp.min(),
            "valid_pct": 100.0 * m_grp.count() / m_grp.size(),
        }
    )
    bulanan_records = [
        {
            "date": dt.strftime("%Y-%m-%d"),
            "valid_pct": round(float(row["valid_pct"]), 1),
            "mean_m": _round_or_none(row["mean_m"], 3),
            "max_m": _round_or_none(row["max_m"], 3),
            "min_m": _round_or_none(row["min_m"], 3),
            "range_m": _round_or_none(row["max_m"] - row["min_m"], 3)
            if pd.notna(row["max_m"]) and pd.notna(row["min_m"])
            else None,
        }
        for dt, row in bulanan_df.iterrows()
    ]

    # Pilih 1 bulan sampel per jam penuh (default sample_month_ym, fallback bulan terlengkap)
    sub_sample_cd = s_cd.loc[sample_month_ym]
    if sub_sample_cd.notna().mean() < 0.90:
        sample_month_ym = bulanan_df["valid_pct"].idxmax().strftime("%Y-%m")
        sub_sample_cd = s_cd.loc[sample_month_ym]

    sub_pred_cd = pred_cd.loc[sample_month_ym]
    sub_res = residu_m.loc[sample_month_ym]
    sample_per_jam = {
        "bulan": sample_month_ym,
        "valid_pct": round(100.0 * float(sub_sample_cd.notna().mean()), 2),
        "time": [dt.strftime("%Y-%m-%d %H:%M:%S") for dt in sub_sample_cd.index],
        "muka_laut_m": [_round_or_none(v, 4) for v in sub_sample_cd.to_numpy()],
        "prediksi_pasut_m": [_round_or_none(v, 4) for v in sub_pred_cd.to_numpy()],
        "residu_non_pasut_m": [_round_or_none(v, 4) for v in sub_res.to_numpy()],
    }

    # Spektrum daya Welch pada 1 tahun dengan validitas tertinggi (fs = 24.0 cpd)
    best_yr = max(tahunan_records, key=lambda r: r["valid_pct"])["tahun"]
    yr_obs = s_cd[s_cd.index.year == best_yr].interpolate(method="linear", limit=12).interpolate(method="linear", limit_direction="both")
    yr_res = residu_m[residu_m.index.year == best_yr].interpolate(method="linear", limit=12).interpolate(method="linear", limit_direction="both")
    nperseg = min(1024, len(yr_obs))
    freqs, psd_obs = signal.welch(yr_obs.to_numpy(dtype="float64"), fs=24.0, window="hann", nperseg=nperseg, noverlap=nperseg // 2, detrend="constant")
    _, psd_res = signal.welch(yr_res.to_numpy(dtype="float64"), fs=24.0, window="hann", nperseg=nperseg, noverlap=nperseg // 2, detrend="constant")
    nz = freqs > 0.0

    return {
        "key": key,
        "name": name,
        "region": region,
        "lat": lat,
        "lon": lon,
        "available": True,
        "source": source_label,
        "reference_note": reference_note,
        "period": f"{START_STR[:10]} s/d {END_STR[:10]}",
        "valid_hours": valid_total,
        "total_hours": len(full_grid),
        "valid_pct_2015_2024": valid_pct,
        "datum_m": datum_m,
        "formzahl": formzahl,
        "konstituen": top15,
        "tahunan_2015_2024": tahunan_records,
        "bulanan_2015_2024": bulanan_records,
        "sample_per_jam": sample_per_jam,
        "spektrum_welch": {
            "tahun_analisis": best_yr,
            "freq_cpd": [round(float(x), 5) for x in freqs[nz]],
            "psd_muka_laut_m2_cpd": [float(f"{x:.6e}") for x in psd_obs[nz]],
            "psd_residu_m2_cpd": [float(f"{x:.6e}") for x in psd_res[nz]],
        },
    }


def build_data_d1(output_path: str | Path = DEFAULT_D1_PATH) -> dict[str, Any]:
    """Unduh otomatis 100% data per jam UHSLC (Padang, Proksi Terdekat Bengkulu, Cilacap) 2015-2024 -> JSON."""
    import requests

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    print("=== [D1] MENGUNDUH & MENGOLAH MUKA LAUT & PASUT OTOMATIS (2015-2024) ===")
    with requests.Session() as session:
        print("[D1] Mengunduh UHSLC 107 Padang/Painan (h107.csv)...")
        txt_pdg = session.get(UHSLC_URLS["padang_fd"], headers=HEADERS, timeout=60).text
        s_pdg_msl = _qc_segment_to_msl_zero(_parse_uhslc_hourly_text(txt_pdg).loc[START_STR:END_STR])

        print("[D1] Mencari otomatis stasiun UHSLC aktif terdekat dari Bengkulu...")
        bkl_proxy = _fetch_nearest_uhslc_to_bengkulu(session)

        print("[D1] Mengunduh UHSLC 162 Cilacap Selatan Jawa (RQDS 2015-2017 + FD 2018-2024)...")
        txt_cl_rq = session.get(UHSLC_URLS["cilacap_rqds"], headers=HEADERS, timeout=60).text
        txt_cl_fd = session.get(UHSLC_URLS["cilacap_fd"], headers=HEADERS, timeout=60).text
        s_cl_1 = _qc_segment_to_msl_zero(_parse_uhslc_hourly_text(txt_cl_rq).loc["2015-01-01 00:00:00":"2017-12-31 23:00:00"])
        s_cl_2 = _qc_segment_to_msl_zero(_parse_uhslc_hourly_text(txt_cl_fd).loc["2018-01-01 00:00:00":"2024-12-31 23:00:00"])
        s_cl_msl = pd.concat([s_cl_1, s_cl_2]).sort_index()

    st_padang = _analyze_station_hourly(
        key="padang_painan",
        name="Padang / Painan (Teluk Bayur)",
        region="Pantai Barat Sumatra",
        lat=-0.9963,
        lon=100.37565,
        series_msl_m=s_pdg_msl,
        source_label="UHSLC Fast Delivery ID 107 (h107.csv)",
        reference_note="Mewakili koridor Padang (-1.00° LS, 100.38° BT) hingga Painan (-1.35° LS, 100.57° BT).",
        sample_month_ym="2021-07",
    )

    if bkl_proxy is not None:
        st_bengkulu = _analyze_station_hourly(
            key="bengkulu",
            name=f"{bkl_proxy['name']} (Proksi Bengkulu)",
            region="Pantai Barat Sumatra (Koridor Bengkulu)",
            lat=bkl_proxy["lat"],
            lon=bkl_proxy["lon"],
            series_msl_m=bkl_proxy["series_msl"],
            source_label=bkl_proxy["source_label"],
            reference_note=(
                f"Stasiun UHSLC terdekat ({bkl_proxy['dist_km']} km dari Pulau Baai Bengkulu) dipilih otomatis "
                "karena data historis 2015–2024 BIG PBAI memerlukan login/reCAPTCHA dan belum tersedia di UHSLC."
            ),
            sample_month_ym="2021-07",
        )
    else:
        st_bengkulu = _analyze_station_hourly(
            key="bengkulu",
            name="Bengkulu (Pulau Baai)",
            region="Pantai Barat Sumatra",
            lat=BENGKULU_LAT,
            lon=BENGKULU_LON,
            series_msl_m=None,
            source_label="Tidak ditemukan stasiun proksi UHSLC aktif di koridor Bengkulu",
            reference_note="Stasiun BIG Pulau Baai (-3.92° LS, 102.28° BT).",
        )

    st_sel_jawa = _analyze_station_hourly(
        key="selatan_jawa",
        name="Cilacap (Selatan Jawa)",
        region="Selatan Jawa",
        lat=-7.72649,
        lon=109.02356,
        series_msl_m=s_cl_msl,
        source_label="UHSLC RQDS (2015–2017) + Fast Delivery ID 162 (2018–2024)",
        reference_note="Segmen RQDS & Fast Delivery diselaraskan ke MSL bersama lalu direferensikan ke Chart Datum LAT = 0 m.",
        sample_month_ym="2021-07",
    )

    sumber_otomatis = dict(UHSLC_URLS)
    if bkl_proxy is not None:
        sumber_otomatis["bengkulu_proxy"] = bkl_proxy["url"]

    data_out = {
        "metadata": {
            "modul": "D1 - Pasang Surut & Muka Laut Stasiun (100% Otomatis UHSLC, Tanpa Sea Level Anomaly)",
            "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "rentang_analisis": "2015-01-01 s/d 2024-12-31",
            "datum_referensi": "Chart Datum (Lowest Astronomical Tide / LAT = 0.000 m)",
            "sumber_otomatis": sumber_otomatis,
        },
        "stasiun": {
            "padang_painan": st_padang,
            "bengkulu": st_bengkulu,
            "selatan_jawa": st_sel_jawa,
        },
    }

    out_file.write_text(json.dumps(data_out, indent=2), encoding="utf-8")
    print(f"[SELESAI D1] Disimpan ke {out_file} ({out_file.stat().st_size / 1024:.1f} KB)")
    for k, st in data_out["stasiun"].items():
        if st["available"]:
            print(
                f"  - {st['name']}: valid={st['valid_pct_2015_2024']}%, "
                f"F={st['formzahl']['F']} ({st['formzahl']['tipe_pasut']}), "
                f"Tunggang Maks (HAT-LAT)={st['datum_m']['tunggang_pasut_maks_m']} m"
            )
        else:
            print(f"  - {st['name']}: BELUM TERSEDIA")
    return data_out


# ==============================================================================
# FUNGSI SIAP TEMPEL UNTUK WEBSITE (STREAMLIT / DASH) & GOOGLE COLAB
# ==============================================================================

def load_data_d1(path: str | Path = DEFAULT_D1_PATH) -> dict[str, Any]:
    """Muat file JSON D1 muka laut & pasut stasiun."""
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def _empty_fig(title: str, msg: str) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(text=msg, xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False, font=dict(size=13, color="#334155"))
    fig.update_layout(title=title, template="plotly_white", xaxis=dict(visible=False), yaxis=dict(visible=False), height=380)
    return fig


def get_ringkasan_stasiun(data: dict[str, Any]) -> pd.DataFrame:
    """Kembalikan tabel ringkasan ketiga stasiun (Formzahl, tipe pasut, datum LAT/MSL/HHWL/HAT)."""
    rows = []
    for k, st in data.get("stasiun", {}).items():
        if st.get("available"):
            dm = st["datum_m"]
            fz = st["formzahl"]
            rows.append(
                {
                    "Kode": k,
                    "Stasiun": st["name"],
                    "Wilayah": st["region"],
                    "Status": "Tersedia (2015–2024)",
                    "Valid (%)": st["valid_pct_2015_2024"],
                    "Formzahl (F)": fz["F"],
                    "Tipe Pasut": fz["tipe_pasut"],
                    "MSL di atas LAT (m)": dm["MSL"],
                    "HHWL (m)": dm["HHWL"],
                    "Tunggang Maks HAT (m)": dm["tunggang_pasut_maks_m"],
                }
            )
        else:
            rows.append(
                {
                    "Kode": k,
                    "Stasiun": st["name"],
                    "Wilayah": st["region"],
                    "Status": "Belum tersedia",
                    "Valid (%)": 0.0,
                    "Formzahl (F)": None,
                    "Tipe Pasut": "Belum tersedia",
                    "MSL di atas LAT (m)": None,
                    "HHWL (m)": None,
                    "Tunggang Maks HAT (m)": None,
                }
            )
    return pd.DataFrame(rows)


def get_tabel_konstituen(data: dict[str, Any], stasiun_key: str = "padang_painan") -> pd.DataFrame:
    """Kembalikan DataFrame 15 konstituen harmonik terbesar UTide."""
    st = data.get("stasiun", {}).get(stasiun_key)
    if not st:
        return pd.DataFrame([{"Status": f"Stasiun '{stasiun_key}' tidak ditemukan."}])
    if not st.get("available"):
        return pd.DataFrame([{"Stasiun": st["name"], "Status": "Belum tersedia", "Keterangan": st.get("message", "")}])
    df = pd.DataFrame(st["konstituen"])
    return df.rename(columns={"nama": "Konstituen", "amplitudo_cm": "Amplitudo (cm)", "fase_deg": "Fase g (°)", "snr": "SNR", "pe_pct": "Energi PE (%)"})


def plot_peta_2d_stasiun(data: dict[str, Any]) -> go.Figure:
    """Peta 2D lokasi 3 stasiun pasut memakai go.Scattergeo (tanpa Scattermapbox/API key)."""
    st_dict = data.get("stasiun", {})
    fig = go.Figure()

    # Koridor pantai Sumatra Barat (Padang-Painan-Bengkulu) -> Selatan Jawa (Cilacap)
    fig.add_trace(
        go.Scattergeo(
            lon=[100.3757, 100.5698, 102.2818, 105.0, 106.54, 109.0236],
            lat=[-0.9963, -1.3502, -3.9194, -5.9, -6.99, -7.7265],
            mode="lines",
            name="Koridor Pesisir Sumatra Barat – Selatan Jawa",
            line=dict(width=3, color="#0284C7", dash="dot"),
            hoverinfo="skip",
        )
    )

    # Titik referensi Painan & Bengkulu (jika memakai proksi)
    fig.add_trace(
        go.Scattergeo(
            lon=[100.5698, BENGKULU_LON],
            lat=[-1.35017, BENGKULU_LAT],
            mode="markers+text",
            name="Titik Referensi Wilayah (Painan & Bengkulu)",
            text=["Painan", "Bengkulu (Ref)"],
            textposition="bottom right",
            marker=dict(size=8, color="#0284C7", symbol="circle-open", line=dict(width=2, color="#0284C7")),
            hovertemplate="<b>%{text}</b><br>Koordinat: %{lat:.2f}°, %{lon:.2f}° BT<extra></extra>",
        )
    )

    avail = [st for st in st_dict.values() if st.get("available")]
    if avail:
        fig.add_trace(
            go.Scattergeo(
                lon=[s["lon"] for s in avail],
                lat=[s["lat"] for s in avail],
                mode="markers+text",
                name="Stasiun Pasut Aktif (2015–2024)",
                text=[s["name"].split(" (")[0] for s in avail],
                textposition="top right",
                marker=dict(size=13, color="#0F766E", line=dict(width=1.5, color="white")),
                customdata=[
                    [s["name"], s["valid_pct_2015_2024"], s["formzahl"]["F"], s["formzahl"]["tipe_pasut"], s["datum_m"]["tunggang_pasut_maks_m"]]
                    for s in avail
                ],
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>"
                    "Valid 2015–2024: %{customdata[1]}%<br>"
                    "Formzahl F: %{customdata[2]} (%{customdata[3]})<br>"
                    "Tunggang Pasut Maks (HAT): %{customdata[4]} m<extra></extra>"
                ),
            )
        )

    fig.update_geos(
        projection_type="mercator",
        resolution=50,
        lonaxis=dict(range=[95, 113], showgrid=True, dtick=2, gridcolor="rgba(100,116,139,0.35)"),
        lataxis=dict(range=[-10, 2], showgrid=True, dtick=2, gridcolor="rgba(100,116,139,0.35)"),
        showcoastlines=True,
        coastlinecolor="#334155",
        showland=True,
        landcolor="#F1F5F9",
        showocean=True,
        oceancolor="#E0F2FE",
        showcountries=True,
        countrycolor="#94A3B8",
    )
    fig.update_layout(
        title="Peta 2D Lokasi Stasiun Pengamatan Pasang Surut (D1: 2015–2024)",
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0),
        margin=dict(l=10, r=10, t=70, b=10),
        height=470,
    )
    return fig


def plot_muka_laut_bulanan(data: dict[str, Any], stasiun_key: str = "padang_painan") -> go.Figure:
    """Plot rata-rata, pasang tertinggi, dan surut terendah bulanan 2015-2024 (meter di atas Chart Datum LAT = 0 m)."""
    st = data.get("stasiun", {}).get(stasiun_key)
    if not st or not st.get("available"):
        nama = st["name"] if st else stasiun_key
        return _empty_fig(f"Muka Laut Bulanan 2015–2024 - {nama}", st.get("message", "Data belum tersedia.") if st else "Stasiun tidak ditemukan.")

    df = pd.DataFrame(st["bulanan_2015_2024"])
    dm = st["datum_m"]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["date"], y=df["max_m"], name="Pasang Tertinggi Bulanan (m)", mode="lines", line=dict(color="#DC2626", width=1.6)))
    fig.add_trace(go.Scatter(x=df["date"], y=df["mean_m"], name="Rata-rata Muka Laut Bulanan (m)", mode="lines+markers", marker=dict(size=4), line=dict(color="#0F172A", width=2.2)))
    fig.add_trace(go.Scatter(x=df["date"], y=df["min_m"], name="Surut Terendah Bulanan (m)", mode="lines", line=dict(color="#0284C7", width=1.6)))

    fig.add_hline(y=dm["MSL"], line_dash="dot", line_color="#475569", annotation_text=f"MSL = {dm['MSL']} m")
    fig.add_hline(y=dm["HHWL"], line_dash="dash", line_color="#B91C1C", annotation_text=f"HHWL = {dm['HHWL']} m")

    fig.update_layout(
        title=f"Variasi Muka Laut Bulanan 2015–2024 (Ref. Chart Datum LAT = 0 m): {st['name']}",
        xaxis_title="Waktu (Bulan)",
        yaxis_title="Elevasi Muka Laut di atas LAT (meter)",
        template="plotly_white",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0),
        height=450,
    )
    return fig


def plot_pasut_per_jam(data: dict[str, Any], stasiun_key: str = "padang_painan") -> go.Figure:
    """Plot pasut per jam 1 bulan (siklus Purnama-Perbani): Observasi vs Prediksi UTide vs Residu Non-Pasut."""
    st = data.get("stasiun", {}).get(stasiun_key)
    if not st or not st.get("available"):
        nama = st["name"] if st else stasiun_key
        return _empty_fig(f"Pasut Per Jam - {nama}", st.get("message", "Data belum tersedia.") if st else "Stasiun tidak ditemukan.")

    sp = st["sample_per_jam"]
    fz = st["formzahl"]
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.10,
        subplot_titles=(
            f"Elevasi Muka Laut Observasi vs Prediksi Harmonik UTide (Bulan {sp['bulan']}, Ref. LAT = 0 m)",
            "Residu Non-Pasut (Observasi − Prediksi UTide) (m)",
        ),
    )

    fig.add_trace(go.Scatter(x=sp["time"], y=sp["muka_laut_m"], name="Observasi Muka Laut (m)", mode="lines", line=dict(color="#64748B", width=1.5)), row=1, col=1)
    fig.add_trace(go.Scatter(x=sp["time"], y=sp["prediksi_pasut_m"], name="Prediksi Pasut UTide (m)", mode="lines", line=dict(color="#0284C7", width=1.6)), row=1, col=1)
    fig.add_trace(go.Scatter(x=sp["time"], y=sp["residu_non_pasut_m"], name="Residu Non-Pasut (m)", mode="lines", line=dict(color="#DC2626", width=1.5)), row=2, col=1)

    fig.update_yaxes(title_text="Elevasi (m)", row=1, col=1)
    fig.update_yaxes(title_text="Residu (m)", row=2, col=1)
    fig.update_layout(
        title=f"Siklus Pasut Per Jam ({sp['bulan']}): {st['name']} | F = {fz['F']} ({fz['tipe_pasut']})",
        template="plotly_white",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="left", x=0.0),
        height=540,
    )
    return fig


def plot_spektrum_pasut(data: dict[str, Any], stasiun_key: str = "padang_painan") -> go.Figure:
    """Plot spektrum daya Welch log-log (m²/cpd vs siklus/hari) untuk memisahkan energi harmonik diurnal & semidiurnal."""
    st = data.get("stasiun", {}).get(stasiun_key)
    if not st or not st.get("available"):
        nama = st["name"] if st else stasiun_key
        return _empty_fig(f"Spektrum Pasut Welch - {nama}", st.get("message", "Data belum tersedia.") if st else "Stasiun tidak ditemukan.")

    w = st["spektrum_welch"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=w["freq_cpd"], y=w["psd_muka_laut_m2_cpd"], name="PSD Muka Laut Observasi", mode="lines", line=dict(color="#0284C7", width=2.0)))
    fig.add_trace(go.Scatter(x=w["freq_cpd"], y=w["psd_residu_m2_cpd"], name="PSD Residu Non-Pasut", mode="lines", line=dict(color="#DC2626", width=1.8)))
    fig.add_vline(x=1.0, line_dash="dot", line_color="#475569", annotation_text="Diurnal (1 cpd)")
    fig.add_vline(x=2.0, line_dash="dot", line_color="#475569", annotation_text="Semidiurnal (2 cpd)")

    fig.update_xaxes(type="log", title_text="Frekuensi (siklus/hari)")
    fig.update_yaxes(type="log", title_text="Power Spectral Density (m²/cpd)")
    fig.update_layout(
        title=f"Spektrum Energi Pasang Surut (Welch, Tahun {w['tahun_analisis']}): {st['name']}",
        template="plotly_white",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0),
        height=430,
    )
    return fig


def plot_perbandingan_datum_stasiun(data: dict[str, Any]) -> go.Figure:
    """Bandingkan 4 konstituen pasut utama (M2, S2, K1, O1) dan datum elevasi antar stasiun tersedia."""
    avail = [st for st in data.get("stasiun", {}).values() if st.get("available")]
    if not avail:
        return _empty_fig("Perbandingan Konstituen & Datum", "Belum ada data stasiun tersedia.")

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Amplitudo 4 Konstituen Harmonik Utama (cm)", "Elevasi Datum Pasut di atas LAT = 0 m (meter)"),
    )
    palette = ["#0F766E", "#2563EB", "#EA580C"]

    for idx, st in enumerate(avail):
        col = palette[idx % len(palette)]
        fz = st["formzahl"]
        dm = st["datum_m"]
        short_name = st["name"].split(" (")[0]

        fig.add_trace(
            go.Bar(
                x=["M2", "S2", "K1", "O1"],
                y=[fz["M2_cm"], fz["S2_cm"], fz["K1_cm"], fz["O1_cm"]],
                name=f"{short_name} (F={fz['F']})",
                marker_color=col,
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Bar(
                x=["LLWL", "MLW", "MSL", "MHW", "HHWL", "HAT"],
                y=[dm["LLWL"], dm["MLW"], dm["MSL"], dm["MHW"], dm["HHWL"], dm["HAT"]],
                name=short_name,
                marker_color=col,
                showlegend=False,
            ),
            row=1,
            col=2,
        )

    fig.update_yaxes(title_text="Amplitudo (cm)", row=1, col=1)
    fig.update_yaxes(title_text="Elevasi di atas LAT (m)", row=1, col=2)
    fig.update_layout(
        title="Perbandingan Karakteristik Pasut & Chart Datum Antar-Stasiun (2015–2024)",
        barmode="group",
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="left", x=0.0),
        height=440,
    )
    return fig


if __name__ == "__main__":
    build_data_d1()
