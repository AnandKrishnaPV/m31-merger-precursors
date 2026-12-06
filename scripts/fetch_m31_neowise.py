#!/usr/bin/env python
"""Bulk-extract NEOWISE-R single-exposure photometry (2013-12 .. 2024-08) for the M31 disk
from IRSA's public HEALPix Parquet copy on AWS S3 (anonymous, read in place).

Real archival data only. Rows are copied as served; the only processing here is the
spatial/quality filter listed below. Nothing is interpolated or filled in.

Region: ellipse around M31 (centre 10.6847, 41.2690; PA 38 deg; semi-axes A x B deg).
Rows kept: inside the ellipse, allwise_cntr > 0 (associated with an AllWISE source, so the
light curve can be grouped by source), and the standard NEOWISE quality cuts
(qual_frame>0, qi_fact>0, saa_sep>0, moon_masked W1W2 '00', cc_flags W1W2 '00', na==0, nb<=2).

Usage: python scripts/fetch_m31_neowise.py --year year5 [--pix 677]
Output: data/m31/neowise/<year>_<pix>.parquet
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.fs as pfs
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "m31" / "neowise"
BUCKET = "nasa-irsa-wise/wise/neowiser/catalogs/p1bs_psd/healpix_k5"
PIXELS = [654, 655, 666, 676, 677, 688]           # nside=32 nested cells covering r<1.4 deg
YEARS = [f"year{i}" for i in range(1, 12)] + ["addendum"]
COLS = ["ra", "dec", "mjd", "w1mpro", "w1sigmpro", "w1snr", "w1rchi2",
        "w2mpro", "w2sigmpro", "w2snr", "w2rchi2", "nb", "na", "cc_flags",
        "qual_frame", "qi_fact", "saa_sep", "moon_masked", "allwise_cntr", "r_allwise"]

RA0, DEC0, PA = 10.6847, 41.2690, 38.0             # M31 centre, disk position angle (E of N)
A_DEG, B_DEG = 1.7, 0.6                             # generous R25-like ellipse


def in_ellipse(ra, dec, a=A_DEG, b=B_DEG):
    dx = (ra - RA0) * np.cos(np.radians(DEC0))
    dy = dec - DEC0
    p = np.radians(PA)
    maj = dx * np.sin(p) + dy * np.cos(p)
    mnr = dx * np.cos(p) - dy * np.sin(p)
    return (maj / a) ** 2 + (mnr / b) ** 2 <= 1.0


def fetch(year: str, pix: int, fs) -> int:
    out = OUT / f"{year}_{pix}.parquet"
    if out.exists():
        return -1
    root = f"{BUCKET}/{year}/neowiser-healpix_k5-{year}.parquet"
    path = f"{root}/healpix_k0={pix // 1024}/healpix_k5={pix}/part0.snappy.parquet"
    d = ds.dataset(path, filesystem=fs, format="parquet")
    box = ((pc.field("ra") > 8.3) & (pc.field("ra") < 13.1) &
           (pc.field("dec") > 39.8) & (pc.field("dec") < 42.8) &
           (pc.field("allwise_cntr") > 0) & (pc.field("qual_frame") > 0) &
           (pc.field("qi_fact") > 0) & (pc.field("saa_sep") > 0) &
           (pc.field("na") == 0) & (pc.field("nb") <= 2))
    t = d.to_table(columns=COLS, filter=box)
    df = t.to_pandas()
    df = df[in_ellipse(df.ra.to_numpy(), df.dec.to_numpy())]
    df = df[(df.moon_masked.astype(str).str[:2] == "00") & (df.cc_flags.astype(str).str[:2] == "00")]
    tmp = out.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    tmp.rename(out)
    return len(df)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", required=True, choices=YEARS)
    ap.add_argument("--pix", type=int, choices=PIXELS)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    fs = pfs.S3FileSystem(region="us-west-2", anonymous=True)
    for pix in ([a.pix] if a.pix else PIXELS):
        t0 = time.time()
        n = fetch(a.year, pix, fs)
        print(f"{a.year} pix {pix}: {'cached' if n < 0 else n} rows, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
