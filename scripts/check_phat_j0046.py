#!/usr/bin/env python
"""Query and archive PHAT Brick 20 (Williams et al. 2014) and MAST HSCv3
photometry around WISEA J004648.83+420418.2, and compute blending diagnostics
for a 2.0 arcsec FWHM ground-based PSF (ZTF).

Outputs (under data/WISEA_J004648.83+420418.2/):
  phat_neighbours.csv    -- VizieR J/ApJS/215/9 sources within 3 arcsec
  hsc_v3_neighbours.csv  -- MAST HSCv3 summary sources within 3 arcsec
  phat_summary.json      -- Primary match photometry and neighbour blend stats
"""
from __future__ import annotations

import io
import json
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "WISEA_J004648.83+420418.2"

VIZIER_URL = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv"
HSC_URL = "https://catalogs.mast.stsci.edu/api/v0.1/hsc/v3/summary.csv"
FILTERS = ("F275W", "F336W", "F475W", "F814W", "F110W", "F160W")
RADIUS_ARCSEC = 3.0
PSF_FWHM_ARCSEC = 2.0


def sep_arcsec(ra1: float, dec1: float, ra2: pd.Series, dec2: pd.Series) -> pd.Series:
    """Compute angular separation in arcseconds via the small-angle projection."""
    cos_dec = np.cos(np.radians(dec1))
    return np.hypot((ra2 - ra1) * cos_dec * 3600.0, (dec2 - dec1) * 3600.0)


def fetch_phat(ra0: float, dec0: float, radius_arcsec: float = RADIUS_ARCSEC) -> pd.DataFrame:
    """Fetch PHAT Brick 20 photometry (J/ApJS/215/9) from the VizieR Harvard mirror."""
    query = urllib.parse.urlencode({
        "-source": "J/ApJS/215/9",
        "-c": f"{ra0} {dec0}",
        "-c.rs": f"{radius_arcsec}",
        "-out.all": "1",
    })
    with urllib.request.urlopen(f"{VIZIER_URL}?{query}", timeout=30) as resp:
        lines = [ln for ln in resp.read().decode().splitlines() if not ln.startswith("#") and ln.strip()]

    # VizieR ASU-TSV emits header, units, and dashed separator on the first 3 lines.
    df = pd.read_csv(io.StringIO("\n".join([lines[0]] + lines[3:])), sep="\t")
    df.columns = [c.strip() for c in df.columns]
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].str.strip()

    num_cols = ["_r", "RAJ2000", "DEJ2000"]
    for filt in FILTERS:
        num_cols.extend([filt, f"s_{filt}"])
    for col in num_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df.sort_values("_r").reset_index(drop=True)


def fetch_hsc(ra0: float, dec0: float, radius_arcsec: float = RADIUS_ARCSEC) -> pd.DataFrame:
    """Fetch MAST Hubble Source Catalog v3 summary rows within radius_arcsec."""
    query = urllib.parse.urlencode({
        "ra": ra0,
        "dec": dec0,
        "radius": radius_arcsec / 3600.0,
        "pagesize": 200,
    })
    with urllib.request.urlopen(f"{HSC_URL}?{query}", timeout=30) as resp:
        lines = [ln for ln in resp.read().decode().splitlines() if not ln.startswith("#")]

    df = pd.read_csv(io.StringIO("\n".join(lines)))
    df["sep_arcsec"] = sep_arcsec(ra0, dec0, df["MatchRA"], df["MatchDec"])
    return df.sort_values("sep_arcsec").reset_index(drop=True)


def summarize_phat(df_phat: pd.DataFrame, df_hsc: pd.DataFrame, ra0: float, dec0: float) -> dict:
    """Compute primary counterpart values and GST=T neighbour blend metrics."""
    star = df_phat.iloc[0]
    hsc_star = df_hsc.iloc[0]

    star_mags = {}
    for filt in FILTERS:
        val = star[filt]
        snr = star[f"s_{filt}"]
        star_mags[filt] = {
            "vega_mag": None if pd.isna(val) else float(val),
            "snr": None if pd.isna(snr) else float(snr),
            "gst": str(star[f"q_{filt}"]),
        }

    sigma_psf = PSF_FWHM_ARCSEC / 2.354820045
    neighbours = df_phat[(df_phat["_r"] > 0.1) & (df_phat["_r"] <= 2.0)].copy()

    neighbour_stats = {}
    for filt in FILTERS:
        good = neighbours[(neighbours[f"q_{filt}"] == "T") & (neighbours[filt] < 90.0)]
        if len(good) == 0:
            neighbour_stats[filt] = {"n_gst_within_2arcsec": 0}
            continue
        fluxes = 10.0 ** (-0.4 * good[filt].to_numpy())
        weights = np.exp(-0.5 * (good["_r"].to_numpy() / sigma_psf) ** 2)
        sum_2arcsec = float(-2.5 * np.log10(fluxes.sum()))
        psf_weighted = float(-2.5 * np.log10(np.sum(weights * fluxes)))

        entry = {
            "n_gst_within_2arcsec": int(len(good)),
            "min_sep_arcsec": float(good["_r"].min()),
            "brightest_mag": float(good[filt].min()),
            "unweighted_sum_mag_2arcsec": sum_2arcsec,
            "psf_weighted_sum_mag_2arcsec": psf_weighted,
        }
        if pd.notna(star[filt]):
            entry["psf_weighted_flux_fraction_of_j0046"] = float(10.0 ** (-0.4 * (psf_weighted - float(star[filt]))))
        neighbour_stats[filt] = entry

    return {
        "query_center_gaia_dr3": {"ra": ra0, "dec": dec0, "radius_arcsec": RADIUS_ARCSEC},
        "psf_fwhm_arcsec": PSF_FWHM_ARCSEC,
        "phat_primary_match": {
            "sep_arcsec": float(star["_r"]),
            "RAJ2000": float(star["RAJ2000"]),
            "DEJ2000": float(star["DEJ2000"]),
            "bands": star_mags,
        },
        "hsc_v3_primary_match": {
            "MatchID": int(hsc_star["MatchID"]),
            "sep_arcsec": float(hsc_star["sep_arcsec"]),
            "CI": float(hsc_star["CI"]),
            "A_F475W": None if pd.isna(hsc_star.get("A_F475W")) else float(hsc_star["A_F475W"]),
            "A_F814W": None if pd.isna(hsc_star.get("A_F814W")) else float(hsc_star["A_F814W"]),
            "W3_F110W": None if pd.isna(hsc_star.get("W3_F110W")) else float(hsc_star["W3_F110W"]),
            "W3_F160W": None if pd.isna(hsc_star.get("W3_F160W")) else float(hsc_star["W3_F160W"]),
        },
        "neighbours_gst_0p1_to_2p0_arcsec": neighbour_stats,
    }


def main() -> None:
    gaia = pd.read_csv(SRC / "gaia_dr3.csv")
    ra0 = float(gaia["ra"].iloc[0])
    dec0 = float(gaia["dec"].iloc[0])

    df_phat = fetch_phat(ra0, dec0)
    df_phat.to_csv(SRC / "phat_neighbours.csv", index=False)

    df_hsc = fetch_hsc(ra0, dec0)
    df_hsc.to_csv(SRC / "hsc_v3_neighbours.csv", index=False)

    summary = summarize_phat(df_phat, df_hsc, ra0, dec0)
    with open(SRC / "phat_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
