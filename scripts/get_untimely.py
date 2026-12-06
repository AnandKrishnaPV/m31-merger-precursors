#!/usr/bin/env python
"""Extract unTimely (unWISE time-domain catalog, neo7; Meisner et al. 2023) detections
around a position, reading IRSA's public HEALPix-partitioned Parquet copy in place on AWS S3
(anonymous, no download of the full ~500 MB partition files).

Source: s3://nasa-irsa-wise/unwise/neo7/catalogs/time_domain/healpix_k5/
        unwise-neo7-time_domain-healpix_k5.parquet/healpix_k0=<k0>/healpix_k5=<k5>/part0.snappy.parquet
Coverage: 2010-01 .. 2020-07 (MJD ~55200-59053), ~16 epochs/band (one per 6-month visit).
Flux in Vega nanomaggies: m_Vega = 22.5 - 2.5 log10(flux).

Usage:
  python scripts/get_untimely.py --name AT2025abao --ra 9.702583 --dec 40.768778 [--radius 6]
Writes data/<name>/untimely_raw.csv and data/<name>/untimely_lc.csv (nearest detection per
epoch/band within --match arcsec, primary==1).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import astropy.units as u
import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.fs as pfs
from astropy_healpix import HEALPix

ROOT = Path(__file__).resolve().parents[1]
BASE = ("nasa-irsa-wise/unwise/neo7/catalogs/time_domain/healpix_k5/"
        "unwise-neo7-time_domain-healpix_k5.parquet")
COLS = ["ra", "dec", "flux", "dflux", "qf", "rchi2", "fracflux", "spread_model", "fwhm",
        "coadd_id", "band", "unwise_detid", "nm", "primary", "flags_unwise", "flags_info",
        "EPOCH", "FORWARD", "MJDMIN", "MJDMAX", "MJDMEAN"]


def sep_arcsec(ra1, dec1, ra2, dec2):
    ra1, dec1, ra2, dec2 = map(np.radians, (ra1, dec1, ra2, dec2))
    s = np.sin((dec2 - dec1) / 2) ** 2 + np.cos(dec1) * np.cos(dec2) * np.sin((ra2 - ra1) / 2) ** 2
    return np.degrees(2 * np.arcsin(np.sqrt(s))) * 3600


def fetch(ra, dec, radius):
    fs = pfs.S3FileSystem(region="us-west-2", anonymous=True)
    hp5 = HEALPix(nside=32, order="nested")
    pix = hp5.cone_search_lonlat(ra * u.deg, dec * u.deg, radius * u.arcsec)
    r = radius / 3600.
    dra = r / np.cos(np.radians(dec))
    tabs = []
    for p in np.atleast_1d(pix):
        k0 = int(p) // 4 ** 5  # nested: parent order-0 pixel
        path = f"{BASE}/healpix_k0={k0}/healpix_k5={int(p)}/part0.snappy.parquet"
        print("  reading", path)
        d = ds.dataset(path, filesystem=fs, format="parquet")
        flt = ((pc.field("ra") > ra - dra) & (pc.field("ra") < ra + dra) &
               (pc.field("dec") > dec - r) & (pc.field("dec") < dec + r))
        tabs.append(d.to_table(columns=COLS, filter=flt).to_pandas())
    df = pd.concat(tabs, ignore_index=True)
    for c in ("coadd_id", "unwise_detid"):
        df[c] = df[c].apply(lambda v: v.decode() if isinstance(v, bytes) else v)
    df["sep"] = sep_arcsec(ra, dec, df.ra, df.dec)
    df = df[df.sep <= radius].sort_values(["band", "MJDMEAN", "sep"])
    with np.errstate(invalid="ignore", divide="ignore"):
        df["mag_vega"] = 22.5 - 2.5 * np.log10(df.flux)
        df["magerr"] = 1.0857 * df.dflux / df.flux
    return df


def lightcurve(df, match):
    """Nearest primary detection per (band, coadd epoch) within `match` arcsec."""
    p = df[(df.primary == 1) & (df.sep <= match)]
    lc = (p.sort_values("sep").groupby(["band", "coadd_id", "EPOCH"], as_index=False).first()
          .sort_values(["band", "MJDMEAN"]))
    lc["n_within_match"] = (p.groupby(["band", "coadd_id", "EPOCH"]).size()
                            .reindex(pd.MultiIndex.from_frame(lc[["band", "coadd_id", "EPOCH"]])).values)
    return lc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--ra", type=float, required=True)
    ap.add_argument("--dec", type=float, required=True)
    ap.add_argument("--radius", type=float, default=8.0, help="extraction radius [arcsec]")
    ap.add_argument("--match", type=float, default=2.0, help="LC match radius [arcsec]")
    a = ap.parse_args()
    out = ROOT / "data" / a.name
    out.mkdir(parents=True, exist_ok=True)
    df = fetch(a.ra, a.dec, a.radius)
    df.to_csv(out / "untimely_raw.csv", index=False)
    print(f"  {len(df)} detections within {a.radius}\"")
    if not len(df):
        print("  NO unTimely detections found")
        return
    lc = lightcurve(df, a.match)
    lc.to_csv(out / "untimely_lc.csv", index=False)
    print(lc[["band", "coadd_id", "EPOCH", "MJDMEAN", "mag_vega", "magerr", "sep", "nm",
              "qf", "fracflux", "flags_unwise", "n_within_match"]].round(3).to_string())


if __name__ == "__main__":
    main()
