#!/usr/bin/env python3
"""
Script 2 (D10): Pengolahan & Visualisasi 2D Indeks Iklim
Wilayah: Padang–Bengkulu (99–103° BT; 1–4° LS) & Ekuator Samudra Hindia (40–120° BT; 16° LS–16° LU)
Rentang Klimatologi: 1991–2025 (Baseline WMO 1991–2020) + MJO Harian 2015–2024 + Grid 2D ERSST v5.

Dapat dijalankan langsung:
    python3 analisis_d10_iklim.py
Dan siap di-import / ditempel langsung di website (Streamlit / Dash) maupun Google Colab.
"""

from __future__ import annotations

import io
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
from plotly.subplots import make_subplots
from scipy import stats

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_D10_PATH = BASE_DIR / "data_d10_indeks_iklim.json"

START_YM = "1991-01-01"
END_YM = "2025-12-01"
MJO_START = "2015-01-01"
MJO_END = "2024-12-31"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "text/csv, text/plain, */*",
}

SOURCES = {
    "dmi": "https://psl.noaa.gov/gcos_wgsp/Timeseries/Data/dmi.had.long.data",
    "wtio": "https://psl.noaa.gov/gcos_wgsp/Timeseries/Data/dmiwest.had.long.data",
    "setio": "https://psl.noaa.gov/gcos_wgsp/Timeseries/Data/dmieast.had.long.data",
    "oni": "https://psl.noaa.gov/data/correlation/oni.data",
    "mjo": "https://www.bom.gov.au/climate/mjo/graphics/rmm.74toRealtime.txt",
    "ersstv5": (
        "https://coastwatch.pfeg.noaa.gov/erddap/griddap/nceiErsstv5.csv"
        "?sst[(1991-01-15T00:00:00Z):1:(2025-12-15T00:00:00Z)][(0.0):1:(0.0)][(-16.0):1:(16.0)][(40.0):1:(120.0)]"
    ),
}


def _round_or_none(val: Any, ndigits: int = 3) -> float | None:
    if val is None:
        return None
    f = float(val)
    if np.isnan(f) or np.isinf(f):
        return None
    return round(f, ndigits)


def _parse_psl_monthly_text(text: str) -> pd.Series:
    lines = text.splitlines()
    p0 = lines[0].strip().split()
    y_min, y_max = int(p0[0]), int(p0[1])
    rows: list[tuple[pd.Timestamp, float]] = []
    for line in lines[1:]:
        parts = line.strip().split()
        if len(parts) < 13:
            continue
        try:
            yr = int(parts[0])
        except ValueError:
            continue
        if yr < y_min or yr > y_max:
            continue
        for m in range(1, 13):
            try:
                val = float(parts[m])
            except ValueError:
                val = np.nan
            if val < -90.0:
                val = np.nan
            rows.append((pd.Timestamp(year=yr, month=m, day=1), val))
    return pd.Series([v for _, v in rows], index=pd.DatetimeIndex([d for d, _ in rows], name="date"), dtype="float64").sort_index()


def _parse_mjo_text(text: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) < 7:
            continue
        try:
            yr, mo, dy = int(parts[0]), int(parts[1]), int(parts[2])
            rmm1 = float(parts[3])
            rmm2 = float(parts[4])
            phase = int(float(parts[5]))
            amp = float(parts[6])
        except ValueError:
            continue
        if abs(rmm1) >= 999.0 or abs(rmm2) >= 999.0 or amp >= 999.0 or phase < 1 or phase > 8:
            rmm1 = rmm2 = amp = phase_val = np.nan
        else:
            phase_val = float(phase)
        rows.append({"date": pd.Timestamp(year=yr, month=mo, day=dy), "RMM1": rmm1, "RMM2": rmm2, "phase": phase_val, "amplitude": amp})
    return pd.DataFrame(rows).set_index("date").sort_index()


def _classify_iod(val: float) -> str:
    if np.isnan(val):
        return "Tidak Tersedia"
    if val >= 0.4:
        return "IOD Positif"
    if val <= -0.4:
        return "IOD Negatif"
    return "Netral"


def _classify_enso(val: float) -> str:
    if np.isnan(val):
        return "Tidak Tersedia"
    if val >= 0.5:
        return "El Nino"
    if val <= -0.5:
        return "La Nina"
    return "Netral"


def _cos_weighted_box_mean(
    grid_vals: np.ndarray,
    lats: np.ndarray,
    lons: np.ndarray,
    lat_min: float,
    lat_max: float,
    lon_min: float,
    lon_max: float,
) -> np.ndarray:
    """Hitung rata-rata area tertimbang cos(lat) pada kotak [lat_min..lat_max, lon_min..lon_max] untuk seluruh bulan (T)."""
    lat_mask = (lats >= lat_min) & (lats <= lat_max)
    lon_mask = (lons >= lon_min) & (lons <= lon_max)
    sub = grid_vals[:, lat_mask, :][:, :, lon_mask]  # (T, n_lat, n_lon)
    w_lat = np.cos(np.radians(lats[lat_mask]))[:, None]
    weights = np.broadcast_to(w_lat, sub.shape[1:])[None, :, :]
    valid = ~np.isnan(sub)
    w_valid = np.where(valid, weights, 0.0)
    num = np.nansum(sub * w_valid, axis=(1, 2))
    den = np.sum(w_valid, axis=(1, 2))
    return np.where(den > 0, num / den, np.nan)


def _grid_to_list(mat: np.ndarray, ndigits: int = 3) -> list[list[float | None]]:
    out: list[list[float | None]] = []
    for row in mat:
        out.append([None if np.isnan(v) else round(float(v), ndigits) for v in row])
    return out


def build_data_d10(output_path: str | Path = DEFAULT_D10_PATH) -> dict[str, Any]:
    """Unduh & olah indeks iklim Padang-Bengkulu (99-103 BT; 1-4 LS) & Ekuator Samudra Hindia (1991-2025)."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    print("=== [D10] MENGUNDUH & MENGOLAH INDEKS IKLIM (1991-2025) ===")
    with requests.Session() as session:
        dmi_s = _parse_psl_monthly_text(session.get(SOURCES["dmi"], headers=HEADERS, timeout=45).text).loc[START_YM:END_YM]
        wtio_s = _parse_psl_monthly_text(session.get(SOURCES["wtio"], headers=HEADERS, timeout=45).text).loc[START_YM:END_YM]
        setio_s = _parse_psl_monthly_text(session.get(SOURCES["setio"], headers=HEADERS, timeout=45).text).loc[START_YM:END_YM]
        oni_s = _parse_psl_monthly_text(session.get(SOURCES["oni"], headers=HEADERS, timeout=45).text).loc[START_YM:END_YM]
        mjo_full = _parse_mjo_text(session.get(SOURCES["mjo"], headers=HEADERS, timeout=45).text).loc[START_YM:"2025-12-31"]

        print("[D10] Mengunduh grid 2D NOAA ERSST v5 Samudra Hindia (1991-2025)...")
        sst_txt = session.get(SOURCES["ersstv5"], headers=HEADERS, timeout=90).text

    df_sst = pd.read_csv(io.StringIO(sst_txt), skiprows=[1])
    df_sst["date"] = pd.to_datetime(df_sst["time"]).dt.tz_localize(None).dt.to_period("M").dt.to_timestamp()
    df_sst["sst"] = pd.to_numeric(df_sst["sst"], errors="coerce")

    dates = np.sort(df_sst["date"].unique())
    lats = np.sort(df_sst["latitude"].unique())
    lons = np.sort(df_sst["longitude"].unique())
    n_t, n_lat, n_lon = len(dates), len(lats), len(lons)

    # Susun kubus 3D (T, lat, lon)
    df_sorted = df_sst.sort_values(["date", "latitude", "longitude"])
    sst_cube = df_sorted["sst"].to_numpy(dtype="float64").reshape(n_t, n_lat, n_lon)
    date_idx = pd.DatetimeIndex(dates)

    # Hitung klimatologi bulanan 1991-2020 (WMO standard baseline) per sel grid & SSTA
    clim_cube = np.full((12, n_lat, n_lon), np.nan, dtype="float64")
    base_mask = (date_idx >= "1991-01-01") & (date_idx <= "2020-12-01")
    for m in range(1, 13):
        m_mask = base_mask & (date_idx.month == m)
        clim_cube[m - 1] = np.nanmean(sst_cube[m_mask], axis=0)

    month_indices = date_idx.month - 1
    ssta_cube = sst_cube - clim_cube[month_indices]

    # Ekstraksi kotak wilayah kajian:
    # 1. Padang-Bengkulu (99-103 BT; 1-4 LS) -> 3 sel laut aktif ERSSTv5 (-2,100), (-4,100), (-4,102)
    sst_pb = _cos_weighted_box_mean(sst_cube, lats, lons, -4.0, -1.0, 99.0, 103.0)
    ssta_pb = _cos_weighted_box_mean(ssta_cube, lats, lons, -4.0, -1.0, 99.0, 103.0)

    # 2. Ekuator Samudra Hindia (50-105 BT; 5 LS-5 LU) + Ekuator Barat & Timur
    sst_eq = _cos_weighted_box_mean(sst_cube, lats, lons, -5.0, 5.0, 50.0, 105.0)
    ssta_eq = _cos_weighted_box_mean(ssta_cube, lats, lons, -5.0, 5.0, 50.0, 105.0)
    ssta_eq_west = _cos_weighted_box_mean(ssta_cube, lats, lons, -5.0, 5.0, 50.0, 70.0)
    ssta_eq_east = _cos_weighted_box_mean(ssta_cube, lats, lons, -5.0, 5.0, 90.0, 105.0)
    eq_zonal_grad = ssta_eq_west - ssta_eq_east

    # Gabungkan seri bulanan 1991-2025
    monthly_df = pd.DataFrame(
        {
            "dmi": dmi_s.reindex(date_idx),
            "wtio": wtio_s.reindex(date_idx),
            "setio": setio_s.reindex(date_idx),
            "oni": oni_s.reindex(date_idx),
            "sst_padang_bengkulu_c": sst_pb,
            "ssta_padang_bengkulu_c": ssta_pb,
            "sst_eq_io_c": sst_eq,
            "ssta_eq_io_c": ssta_eq,
            "ssta_eq_west_c": ssta_eq_west,
            "ssta_eq_east_c": ssta_eq_east,
            "eq_zonal_gradient_c": eq_zonal_grad,
        },
        index=date_idx,
    )
    monthly_df["iod_phase"] = [_classify_iod(v) for v in monthly_df["dmi"].to_numpy()]
    monthly_df["enso_phase"] = [_classify_enso(v) for v in monthly_df["oni"].to_numpy()]

    # Matriks 2D spasial untuk Peta 2D
    idx_2019_10 = int(np.where(date_idx == pd.Timestamp("2019-10-01"))[0][0])
    iod_pos_mask = (monthly_df["dmi"] >= 0.4).to_numpy()
    iod_neg_mask = (monthly_df["dmi"] <= -0.4).to_numpy()
    dec_15_24_mask = ((date_idx >= "2015-01-01") & (date_idx <= "2024-12-01"))

    spatial_2d = {
        "lat": [float(x) for x in lats],
        "lon": [float(x) for x in lons],
        "region_boxes": {
            "padang_bengkulu": {"lat_min": -4.0, "lat_max": -1.0, "lon_min": 99.0, "lon_max": 103.0, "label": "Padang–Bengkulu (99–103° BT; 1–4° LS)"},
            "equator_io": {"lat_min": -5.0, "lat_max": 5.0, "lon_min": 50.0, "lon_max": 105.0, "label": "Ekuator Samudra Hindia (50–105° BT; 5° LS–5° LU)"},
            "wtio": {"lat_min": -10.0, "lat_max": 10.0, "lon_min": 50.0, "lon_max": 70.0, "label": "Kotak IOD Barat / WTIO (50–70° BT; 10° LS–10° LU)"},
            "setio": {"lat_min": -10.0, "lat_max": 0.0, "lon_min": 90.0, "lon_max": 110.0, "label": "Kotak IOD Timur / SETIO (90–110° BT; 0–10° LS)"},
        },
        "grids": {
            "klimatologi_sst_1991_2020": _grid_to_list(np.nanmean(clim_cube, axis=0), 3),
            "puncak_iod_2019_10": _grid_to_list(ssta_cube[idx_2019_10], 3),
            "komposit_iod_positif": _grid_to_list(np.nanmean(ssta_cube[iod_pos_mask], axis=0), 3),
            "komposit_iod_negatif": _grid_to_list(np.nanmean(ssta_cube[iod_neg_mask], axis=0), 3),
            "rata2_2015_2024": _grid_to_list(np.nanmean(ssta_cube[dec_15_24_mask], axis=0), 3),
        },
    }

    # Korelasi & KPI iklim
    valid_pb_dmi = monthly_df[["dmi", "ssta_padang_bengkulu_c"]].dropna()
    r_dmi_pb, _ = stats.pearsonr(valid_pb_dmi["dmi"], valid_pb_dmi["ssta_padang_bengkulu_c"])

    valid_pb_oni = monthly_df[["oni", "ssta_padang_bengkulu_c"]].dropna()
    r_oni_pb, _ = stats.pearsonr(valid_pb_oni["oni"], valid_pb_oni["ssta_padang_bengkulu_c"])

    valid_dmi_grad = monthly_df[["dmi", "eq_zonal_gradient_c"]].dropna()
    r_dmi_grad, _ = stats.pearsonr(valid_dmi_grad["dmi"], valid_dmi_grad["eq_zonal_gradient_c"])

    iod2019 = monthly_df.loc["2019-07-01":"2019-12-01"]
    dmi_peak_19_dt = iod2019["dmi"].idxmax()
    ssta_min_19_dt = iod2019["ssta_padang_bengkulu_c"].idxmin()

    # MJO harian 2015-2024 + statistik fase 1991-2025
    mjo_15_24 = mjo_full.loc[MJO_START:MJO_END]
    active_mjo_all = mjo_full[mjo_full["amplitude"] > 1.0].dropna(subset=["phase"])
    active_mjo_15_24 = mjo_15_24[mjo_15_24["amplitude"] > 1.0].dropna(subset=["phase"])

    mjo_phase_stats = []
    for ph in range(1, 9):
        sub_all = active_mjo_all[active_mjo_all["phase"] == ph]
        sub_dec = active_mjo_15_24[active_mjo_15_24["phase"] == ph]
        mjo_phase_stats.append(
            {
                "phase": ph,
                "n_days_1991_2025": int(len(sub_all)),
                "pct_active_1991_2025": round(100.0 * len(sub_all) / max(1, len(active_mjo_all)), 2),
                "mean_amp_1991_2025": round(float(sub_all["amplitude"].mean()), 3) if len(sub_all) else None,
                "n_days_2015_2024": int(len(sub_dec)),
                "pct_active_2015_2024": round(100.0 * len(sub_dec) / max(1, len(active_mjo_15_24)), 2),
            }
        )

    kpi_iklim = {
        "rentang_klimatologi": "1991-01 s/d 2025-12 (Baseline WMO 1991-2020)",
        "jumlah_bulan": len(monthly_df),
        "bulan_iod_positif": int(iod_pos_mask.sum()),
        "bulan_iod_negatif": int(iod_neg_mask.sum()),
        "bulan_el_nino": int((monthly_df["enso_phase"] == "El Nino").sum()),
        "bulan_la_nina": int((monthly_df["enso_phase"] == "La Nina").sum()),
        "r_dmi_vs_ssta_padang_bengkulu": round(float(r_dmi_pb), 4),
        "r_oni_vs_ssta_padang_bengkulu": round(float(r_oni_pb), 4),
        "r_dmi_vs_gradien_zonal_ekuator": round(float(r_dmi_grad), 4),
        "iod_2019_dmi_puncak": round(float(iod2019.loc[dmi_peak_19_dt, "dmi"]), 3),
        "iod_2019_dmi_puncak_bulan": dmi_peak_19_dt.strftime("%Y-%m"),
        "iod_2019_ssta_padang_bengkulu_min_c": round(float(iod2019.loc[ssta_min_19_dt, "ssta_padang_bengkulu_c"]), 3),
        "iod_2019_ssta_padang_bengkulu_min_bulan": ssta_min_19_dt.strftime("%Y-%m"),
        "mean_sst_padang_bengkulu_1991_2025_c": round(float(monthly_df["sst_padang_bengkulu_c"].mean()), 2),
        "mean_sst_ekuator_io_1991_2025_c": round(float(monthly_df["sst_eq_io_c"].mean()), 2),
        "mjo_hari_aktif_amp_gt_1_2015_2024": int(len(active_mjo_15_24)),
        "mjo_persen_aktif_2015_2024": round(100.0 * len(active_mjo_15_24) / max(1, len(mjo_15_24)), 2),
    }

    monthly_records = [
        {
            "date": dt.strftime("%Y-%m-%d"),
            "dmi": _round_or_none(r["dmi"], 3),
            "wtio": _round_or_none(r["wtio"], 3),
            "setio": _round_or_none(r["setio"], 3),
            "oni": _round_or_none(r["oni"], 3),
            "iod_phase": r["iod_phase"],
            "enso_phase": r["enso_phase"],
            "sst_padang_bengkulu_c": _round_or_none(r["sst_padang_bengkulu_c"], 3),
            "ssta_padang_bengkulu_c": _round_or_none(r["ssta_padang_bengkulu_c"], 3),
            "sst_eq_io_c": _round_or_none(r["sst_eq_io_c"], 3),
            "ssta_eq_io_c": _round_or_none(r["ssta_eq_io_c"], 3),
            "ssta_eq_west_c": _round_or_none(r["ssta_eq_west_c"], 3),
            "ssta_eq_east_c": _round_or_none(r["ssta_eq_east_c"], 3),
            "eq_zonal_gradient_c": _round_or_none(r["eq_zonal_gradient_c"], 3),
        }
        for dt, r in monthly_df.iterrows()
    ]

    mjo_daily_records = [
        {
            "date": dt.strftime("%Y-%m-%d"),
            "RMM1": _round_or_none(r["RMM1"], 4),
            "RMM2": _round_or_none(r["RMM2"], 4),
            "phase": int(r["phase"]) if pd.notna(r["phase"]) else None,
            "amplitude": _round_or_none(r["amplitude"], 4),
        }
        for dt, r in mjo_15_24.iterrows()
    ]

    data_out = {
        "metadata": {
            "modul": "D10 - Indeks Iklim Regional Padang-Bengkulu (99-103 BT; 1-4 LS) & Ekuator Samudra Hindia",
            "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "rentang_indeks_bulanan": "1991-01-01 s/d 2025-12-01 (Baseline WMO 1991-2020)",
            "rentang_mjo_harian": f"{MJO_START} s/d {MJO_END}",
            "sumber": SOURCES,
        },
        "kpi_iklim": kpi_iklim,
        "monthly_indices": monthly_records,
        "mjo_daily_2015_2024": mjo_daily_records,
        "mjo_phase_stats": mjo_phase_stats,
        "spatial_2d_indian_ocean": spatial_2d,
    }

    out_file.write_text(json.dumps(data_out, indent=2), encoding="utf-8")
    print(f"[SELESAI D10] Disimpan ke {out_file} ({out_file.stat().st_size / 1024:.1f} KB)")
    for k, v in kpi_iklim.items():
        print(f"  - {k}: {v}")
    return data_out


# ==============================================================================
# FUNGSI SIAP TEMPEL UNTUK WEBSITE (STREAMLIT / DASH) & GOOGLE COLAB
# ==============================================================================

def load_data_d10(path: str | Path = DEFAULT_D10_PATH) -> dict[str, Any]:
    """Muat file JSON D10 indeks iklim Padang-Bengkulu & Samudra Hindia."""
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def get_ringkasan_iklim(data: dict[str, Any]) -> pd.DataFrame:
    """Kembalikan DataFrame ringkasan KPI iklim (1991-2025)."""
    kpi = data.get("kpi_iklim", {})
    rows = [{"Indikator Iklim": k, "Nilai": v} for k, v in kpi.items()]
    return pd.DataFrame(rows)


def plot_peta_2d_anomali_sst(data: dict[str, Any], skenario: str = "puncak_iod_2019") -> go.Figure:
    """
    Peta 2D spasial SST / Anomali SST Samudra Hindia (40-120 BT; 16 LS-16 LU) menggunakan Heatmap + kotak wilayah kajian.
    Pilihan skenario:
      - 'puncak_iod_2019'       : Anomali SST Oktober 2019 (Puncak IOD Positif)
      - 'komposit_iod_positif'  : Komposit Rata-rata SSTA saat IOD Positif (DMI >= +0.4)
      - 'komposit_iod_negatif'  : Komposit Rata-rata SSTA saat IOD Negatif (DMI <= -0.4)
      - 'rata2_2015_2024'       : Rata-rata Anomali SST Dekade 2015-2024
      - 'klimatologi_sst'       : Klimatologi Rata-rata SST Tahunan 1991-2020 (°C)
    """
    sp = data["spatial_2d_indian_ocean"]
    lats = sp["lat"]
    lons = sp["lon"]
    boxes = sp["region_boxes"]
    grids = sp["grids"]

    key_map = {
        "puncak_iod_2019": ("puncak_iod_2019_10", "Anomali SST Puncak IOD Positif (Oktober 2019)", "RdBu_r", -2.5, 2.5, "SSTA (°C)"),
        "komposit_iod_positif": ("komposit_iod_positif", "Komposit Anomali SST saat IOD Positif (DMI ≥ +0.4 °C, 1991–2025)", "RdBu_r", -1.2, 1.2, "SSTA (°C)"),
        "komposit_iod_negatif": ("komposit_iod_negatif", "Komposit Anomali SST saat IOD Negatif (DMI ≤ −0.4 °C, 1991–2025)", "RdBu_r", -1.2, 1.2, "SSTA (°C)"),
        "rata2_2015_2024": ("rata2_2015_2024", "Rata-rata Anomali SST Dekade 2015–2024 (Baseline 1991–2020)", "RdBu_r", -1.0, 1.0, "SSTA (°C)"),
        "klimatologi_sst": ("klimatologi_sst_1991_2020", "Klimatologi Suhu Permukaan Laut (SST) Samudra Hindia 1991–2020", "Turbo", 24.0, 30.5, "SST (°C)"),
    }
    grid_key, title, cscale, zmin, zmax, cbar_title = key_map.get(skenario, key_map["puncak_iod_2019"])
    z_mat = grids[grid_key]

    fig = go.Figure()
    fig.add_trace(
        go.Heatmap(
            x=lons,
            y=lats,
            z=z_mat,
            colorscale=cscale,
            zmin=zmin,
            zmax=zmax,
            zsmooth="best",
            connectgaps=False,
            colorbar=dict(title=cbar_title),
            hovertemplate="Bujur: %{x}° BT<br>Lintang: %{y}°<br>Nilai: %{z:.2f} °C<extra></extra>",
        )
    )

    # Tambahkan garis batas kotak wilayah kajian (Padang-Bengkulu, Ekuator IO, WTIO, SETIO)
    box_styles = [
        ("padang_bengkulu", "#0F172A", 3.0, "solid"),
        ("equator_io", "#15803D", 2.0, "dash"),
        ("wtio", "#B91C1C", 1.5, "dot"),
        ("setio", "#1D4ED8", 1.5, "dot"),
    ]
    for bkey, color, width, dash in box_styles:
        b = boxes[bkey]
        fig.add_trace(
            go.Scatter(
                x=[b["lon_min"], b["lon_max"], b["lon_max"], b["lon_min"], b["lon_min"]],
                y=[b["lat_min"], b["lat_min"], b["lat_max"], b["lat_max"], b["lat_min"]],
                mode="lines",
                name=b["label"],
                line=dict(color=color, width=width, dash=dash),
            )
        )

    fig.update_layout(
        title=title,
        xaxis_title="Bujur (° BT)",
        yaxis_title="Lintang (° LS / ° LU)",
        plot_bgcolor="#CBD5E1",  # Area daratan (NaN pada ERSSTv5) tampak sebagai daratan abu-abu bersih
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0),
        height=490,
    )
    return fig


def plot_dmi_dan_sst_padang_bengkulu(data: dict[str, Any]) -> go.Figure:
    """Plot DMI bulanan (1991-2025) vs Anomali SST lokal kotak Padang-Bengkulu (99-103 BT; 1-4 LS)."""
    df = pd.DataFrame(data.get("monthly_indices", []))
    kpi = data.get("kpi_iklim", {})

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    colors = ["#DC2626" if (v is not None and v >= 0.4) else "#2563EB" if (v is not None and v <= -0.4) else "#94A3B8" for v in df["dmi"]]

    fig.add_trace(go.Bar(x=df["date"], y=df["dmi"], name="DMI (°C)", marker_color=colors, opacity=0.55), secondary_y=False)
    fig.add_trace(
        go.Scatter(
            x=df["date"],
            y=df["ssta_padang_bengkulu_c"],
            name="Anomali SST Padang–Bengkulu 99–103° BT; 1–4° LS (°C)",
            mode="lines",
            line=dict(color="#0F172A", width=1.8),
        ),
        secondary_y=True,
    )

    fig.add_vrect(x0="2019-07-01", x1="2019-12-31", fillcolor="rgba(220,38,38,0.12)", line_width=1, line_dash="dot", line_color="#DC2626", annotation_text="IOD Positif 2019", annotation_position="top left")
    fig.add_vrect(x0="2023-08-01", x1="2023-12-31", fillcolor="rgba(234,88,12,0.10)", line_width=1, line_dash="dot", line_color="#EA580C", annotation_text="IOD Positif 2023", annotation_position="top right")

    fig.update_yaxes(title_text="Dipole Mode Index - DMI (°C)", secondary_y=False, range=[-1.5, 1.5])
    fig.update_yaxes(title_text="Anomali SST Padang–Bengkulu (°C)", secondary_y=True, range=[-2.5, 2.5])
    fig.update_layout(
        title=f"Indeks DMI vs Anomali SST Lokal Padang–Bengkulu (1991–2025) | r = {kpi.get('r_dmi_vs_ssta_padang_bengkulu')}",
        template="plotly_white",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0),
        height=460,
    )
    return fig


def plot_indeks_ekuator_hindia(data: dict[str, Any]) -> go.Figure:
    """Plot dinamika Ekuator Samudra Hindia: WTIO (Barat), SETIO (Timur), Gradien Zonal Ekuator, & ONI."""
    df = pd.DataFrame(data.get("monthly_indices", []))
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.10,
        subplot_titles=(
            "Anomali SST Kotak IOD Barat (WTIO) vs Timur (SETIO) & Gradien Zonal Ekuator",
            "Oceanic Nino Index (ONI) vs Anomali SST Rata-rata Ekuator Samudra Hindia",
        ),
    )

    fig.add_trace(go.Scatter(x=df["date"], y=df["wtio"], name="WTIO Barat (°C)", mode="lines", line=dict(color="#DC2626", width=1.6)), row=1, col=1)
    fig.add_trace(go.Scatter(x=df["date"], y=df["setio"], name="SETIO Timur / Sumatra–Jawa (°C)", mode="lines", line=dict(color="#0284C7", width=1.6)), row=1, col=1)
    fig.add_trace(go.Scatter(x=df["date"], y=df["eq_zonal_gradient_c"], name="Gradien Zonal Ekuator (Barat − Timur, °C)", mode="lines", line=dict(color="#0F766E", width=1.8, dash="dot")), row=1, col=1)

    fig.add_trace(go.Bar(x=df["date"], y=df["oni"], name="ONI ENSO (°C)", marker_color="#EA580C", opacity=0.45), row=2, col=1)
    fig.add_trace(go.Scatter(x=df["date"], y=df["ssta_eq_io_c"], name="Anomali SST Ekuator Samudra Hindia (°C)", mode="lines", line=dict(color="#0F172A", width=1.8)), row=2, col=1)

    fig.update_yaxes(title_text="Anomali (°C)", row=1, col=1)
    fig.update_yaxes(title_text="Indeks (°C)", row=2, col=1)
    fig.update_layout(
        title="Indeks Iklim Ekuator Samudra Hindia & Pasifik Tropis (1991–2025)",
        template="plotly_white",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="left", x=0.0),
        height=560,
    )
    return fig


def plot_mjo_diagram_fase(data: dict[str, Any], tahun: int = 2019) -> go.Figure:
    """Plot Diagram Fase 2D RMM1 vs RMM2 (Wheeler-Hendon) untuk tahun pilihan (2015-2024)."""
    df = pd.DataFrame(data.get("mjo_daily_2015_2024", []))
    df["dt"] = pd.to_datetime(df["date"])
    sub = df[df["dt"].dt.year == int(tahun)].dropna(subset=["RMM1", "RMM2"]).copy()

    fig = go.Figure()
    # Lingkaran batas MJO aktif (radius = 1.0) & garis sumbu/diagonal pembagi 8 fase
    theta = np.linspace(0, 2 * np.pi, 180)
    fig.add_trace(go.Scatter(x=np.cos(theta), y=np.sin(theta), mode="lines", name="Batas Aktif (Amp = 1.0)", line=dict(color="#475569", dash="dash")))
    for x0, y0, x1, y1 in [(-4, 0, 4, 0), (0, -4, 0, 4), (-3.5, -3.5, 3.5, 3.5), (-3.5, 3.5, 3.5, -3.5)]:
        fig.add_trace(go.Scatter(x=[x0, x1], y=[y0, y1], mode="lines", line=dict(color="rgba(148,163,184,0.45)", width=1), showlegend=False, hoverinfo="skip"))

    # Anotasi nomor fase & lokasi konvektif utama
    annots = [
        (-2.8, -1.2, "Fase 1 (Afrika)"), (-1.2, -2.8, "Fase 2 (Hindia Barat)"),
        (1.2, -2.8, "Fase 3 (Hindia Timur/Sumatra)"), (2.8, -1.2, "Fase 4 (Benua Maritim)"),
        (2.8, 1.2, "Fase 5 (Benua Maritim)"), (1.2, 2.8, "Fase 6 (Pasifik Barat)"),
        (-1.2, 2.8, "Fase 7 (Pasifik Tengah)"), (-2.8, 1.2, "Fase 8 (Hemisfer Barat)"),
    ]
    for ax, ay, lbl in annots:
        fig.add_annotation(x=ax, y=ay, text=lbl, showarrow=False, font=dict(size=10, color="#475569"))

    fig.add_trace(
        go.Scatter(
            x=sub["RMM1"],
            y=sub["RMM2"],
            mode="lines+markers",
            name=f"Lintasan RMM ({tahun})",
            line=dict(color="#94A3B8", width=1.1),
            marker=dict(size=6, color=sub["dt"].dt.month, colorscale="Turbo", colorbar=dict(title="Bulan"), showscale=True),
            customdata=list(zip(sub["date"], sub["phase"], sub["amplitude"])),
            hovertemplate="Tanggal: %{customdata[0]}<br>RMM1: %{x:.2f}, RMM2: %{y:.2f}<br>Fase: %{customdata[1]} (Amp: %{customdata[2]:.2f})<extra></extra>",
        )
    )

    fig.update_layout(
        title=f"Diagram Fase 2D MJO (Wheeler–Hendon RMM1 vs RMM2) Tahun {tahun}",
        xaxis_title="RMM1",
        yaxis_title="RMM2",
        xaxis=dict(range=[-4.0, 4.0], scaleanchor="y", scaleratio=1),
        yaxis=dict(range=[-4.0, 4.0]),
        template="plotly_white",
        height=520,
    )
    return fig


def plot_mjo_amplitudo_dan_distribusi(data: dict[str, Any]) -> go.Figure:
    """Plot deret waktu amplitudo MJO harian (2015-2024) dan distribusi frekuensi fase aktif 1-8."""
    df_d = pd.DataFrame(data.get("mjo_daily_2015_2024", []))
    df_p = pd.DataFrame(data.get("mjo_phase_stats", []))

    fig = make_subplots(
        rows=1,
        cols=2,
        column_widths=[0.62, 0.38],
        subplot_titles=("Amplitudo MJO Harian (2015–2024, Batas Aktif = 1.0)", "Distribusi Frekuensi MJO Aktif per Fase (1991–2025)"),
    )

    fig.add_trace(go.Scatter(x=df_d["date"], y=df_d["amplitude"], name="Amplitudo RMM", mode="lines", line=dict(color="#0F766E", width=1.2)), row=1, col=1)
    fig.add_hline(y=1.0, line_dash="dash", line_color="#DC2626", row=1, col=1)

    bar_cols = ["#0284C7" if p in (2, 3, 4) else "#64748B" for p in df_p["phase"]]
    fig.add_trace(
        go.Bar(
            x=[f"F{p}" for p in df_p["phase"]],
            y=df_p["pct_active_1991_2025"],
            marker_color=bar_cols,
            name="Persentase Hari Aktif (%)",
            text=[f"{v:.1f}%" for v in df_p["pct_active_1991_2025"]],
            textposition="outside",
        ),
        row=1,
        col=2,
    )

    fig.update_yaxes(title_text="Amplitudo RMM", row=1, col=1)
    fig.update_yaxes(title_text="Proporsi Hari Aktif (%)", row=1, col=2)
    fig.update_layout(
        title="Aktivitas & Distribusi Fase Madden–Julian Oscillation (MJO)",
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="left", x=0.0),
        height=440,
    )
    return fig


if __name__ == "__main__":
    build_data_d10()
