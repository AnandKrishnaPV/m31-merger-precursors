#!/usr/bin/env python
"""Fetch archival WISE/NEOWISE and ZTF light curves for a position.

Real archival data only: every number written by this script comes straight
from IRSA (TAP for AllWISE/NEOWISE, the ZTF lightcurve API). If a query fails
or returns nothing, that is logged and written to the summary; nothing is
filled in.

Usage
-----
  python scripts/get_lightcurves.py --name AT2025abao --ra 9.702583 --dec 40.768778 --tmark 60967.82
  python scripts/get_lightcurves.py --targets data/test_targets.csv     # all rows

Outputs (per target, in data/<name>/):
  neowise_raw.csv      every NEOWISE-R single-exposure detection in the radius, with
                       a boolean column 'good' and the reason for rejection
  allwise_mep_raw.csv  same for AllWISE multi-epoch photometry (2010-2011)
  wise_binned.csv      per-visit medians of the good epochs (W1, W2, W1-W2)
  allwise_neighbours.csv  AllWISE catalog sources within --nbr-radius (blend check)
  ztf_<band>_raw.csv   ZTF DR lightcurve points (all objects within radius)
  summary.json         counts, cuts and blending diagnostics
and figures/<name>_lc.png.

Quality cuts (NEOWISE Explanatory Supplement, sec. II.3 / AllWISE sec. 3.2):
  qual_frame > 0           (NEOWISE only; frame quality)
  qi_fact > 0              (image quality factor)
  saa_sep > 0              (not inside the SAA)
  moon_masked == '00'      (no moon contamination in W1/W2)
  cc_flags[0:2] == '00'    (no diffraction/persistence/halo/ghost artefacts in W1/W2)
  na == 0                  (not actively deblended; NEOWISE only, see quality_flags)
  nb <= NB_MAX (default 2) (number of PSF components blended; 1 = isolated)
  w?sigmpro not null       (profile-fit measurement, not an upper limit)
Each band is cut separately on its own sigmpro; the remaining cuts are shared.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
TAP_URL = "https://irsa.ipac.caltech.edu/TAP"
ZTF_URL = "https://irsa.ipac.caltech.edu/cgi-bin/ZTF/nph_light_curves"

NEOWISE_COLS = ("ra,dec,mjd,w1mpro,w1sigmpro,w1snr,w1rchi2,w2mpro,w2sigmpro,w2snr,"
                "w2rchi2,nb,na,cc_flags,ph_qual,qual_frame,qi_fact,saa_sep,"
                "moon_masked,w1sat,w2sat,allwise_cntr,r_allwise,"
                "w1mpro_allwise,w2mpro_allwise,source_id")
ALLWISE_MEP_COLS = ("ra,dec,mjd,w1mpro_ep,w1sigmpro_ep,w1rchi2_ep,w2mpro_ep,"
                    "w2sigmpro_ep,w2rchi2_ep,nb,na,cc_flags,qi_fact,saa_sep,"
                    "moon_masked,cntr_mf,source_id_mf")
ALLWISE_PSD_COLS = ("designation,ra,dec,w1mpro,w1sigmpro,w2mpro,w2sigmpro,"
                    "w1rchi2,w2rchi2,nb,na,cc_flags,ext_flg,ph_qual,var_flg,cntr")


# --------------------------------------------------------------------------- IRSA TAP
def tap_query(adql: str, retries: int = 3) -> pd.DataFrame:
    import pyvo
    svc = pyvo.dal.TAPService(TAP_URL)
    last = None
    for i in range(retries):
        try:
            return svc.run_sync(adql).to_table().to_pandas()
        except Exception as e:  # network / service errors: retry, then re-raise
            last = e
            print(f"  TAP attempt {i + 1} failed: {e}", file=sys.stderr)
            time.sleep(5 * (i + 1))
    raise RuntimeError(f"TAP query failed after {retries} attempts: {last}")


def cone(table: str, cols: str, ra: float, dec: float, r_arcsec: float) -> pd.DataFrame:
    adql = (f"SELECT {cols} FROM {table} WHERE CONTAINS(POINT('ICRS',ra,dec),"
            f"CIRCLE('ICRS',{ra:.7f},{dec:.7f},{r_arcsec / 3600.:.7f}))=1")
    df = tap_query(adql)
    for c in df.columns:  # bytes -> str for flag columns
        if df[c].dtype == object:
            df[c] = df[c].apply(lambda v: v.decode() if isinstance(v, bytes) else v)
    return df


FLAG_DTYPES = {"cc_flags": str, "moon_masked": str, "ph_qual": str, "var_flg": str}


def cached_cone(path: Path, use_cache: bool, *args) -> pd.DataFrame:
    """Re-use a previously downloaded raw table (real IRSA output) if requested."""
    if use_cache and path.exists():
        print(f"  using cached {path.name}")
        df = pd.read_csv(path, dtype=FLAG_DTYPES)
        return df.drop(columns=[c for c in ("sep", "fail", "survey") if c in df.columns])
    return cone(*args)


def sep_arcsec(ra1, dec1, ra2, dec2):
    ra1, dec1, ra2, dec2 = map(np.radians, (ra1, dec1, ra2, dec2))
    s = np.sin((dec2 - dec1) / 2) ** 2 + np.cos(dec1) * np.cos(dec2) * np.sin((ra2 - ra1) / 2) ** 2
    return np.degrees(2 * np.arcsin(np.sqrt(s))) * 3600


def quality_flags(df: pd.DataFrame, neowise: bool, nb_max: int) -> pd.Series:
    # NB: in allwise_p3as_mep, nb/na/cc_flags are inherited from the AllWISE *catalog*
    # source (the multi-frame fit), not measured per epoch. An AllWISE source that was
    # actively deblended (na=1) therefore loses every epoch if na==0 is enforced, so for
    # AllWISE the na cut is not applied (it is recorded in summary.json instead).
    """Return a string per row listing failed shared cuts ('' = passes)."""
    fails = pd.Series([""] * len(df), index=df.index, dtype=object)

    def add(mask, label):
        fails.loc[mask] = fails.loc[mask] + label + ";"

    if neowise:
        add(~(df.qual_frame > 0), "qual_frame")
    add(~(df.qi_fact > 0), "qi_fact")
    add(~(df.saa_sep > 0), "saa_sep")
    add(df.moon_masked.astype(str).str.zfill(2).str[:2] != "00", "moon_masked")
    add(df.cc_flags.astype(str).str.zfill(4).str[:2] != "00", "cc_flags")
    if neowise:
        add(~(df.na == 0), "na")
    add(~(df.nb <= nb_max), "nb")
    return fails


def bin_visits(mjd: np.ndarray, mag: np.ndarray, gap: float = 100.0) -> pd.DataFrame:
    """Group epochs into visits (WISE visits a given sky position every ~6 months;
    exposures within a visit span ~1-2 days). Median mag, err = std/sqrt(n)."""
    order = np.argsort(mjd)
    mjd, mag = mjd[order], mag[order]
    if len(mjd) == 0:
        return pd.DataFrame({c: pd.Series(dtype=float) for c in ["mjd", "mag", "err", "n", "std"]})
    vid = np.concatenate([[0], np.cumsum(np.diff(mjd) > gap)])
    rows = []
    for v in np.unique(vid):
        m = vid == v
        n = m.sum()
        std = np.std(mag[m], ddof=1) if n > 1 else np.nan
        rows.append(dict(mjd=np.median(mjd[m]), mag=np.median(mag[m]),
                         err=std / np.sqrt(n) if n > 1 else np.nan, n=int(n), std=std))
    return pd.DataFrame(rows)


def wise_lightcurve(name, ra, dec, radius, nb_max, outdir, summary, use_cache=False):
    out = {}
    # ---- NEOWISE-R single exposure (2013-12 .. 2024-08)
    print("  querying neowiser_p1bs_psd ...")
    neo = cached_cone(outdir / "neowise_raw.csv", use_cache,
                      "neowiser_p1bs_psd", NEOWISE_COLS, ra, dec, radius)
    neo["sep"] = sep_arcsec(ra, dec, neo.ra, neo.dec)
    neo["fail"] = quality_flags(neo, True, nb_max)
    neo["survey"] = "NEOWISE"
    neo.to_csv(outdir / "neowise_raw.csv", index=False)
    # ---- AllWISE multi-epoch (2010-01 .. 2011-02)
    print("  querying allwise_p3as_mep ...")
    mep = cached_cone(outdir / "allwise_mep_raw.csv", use_cache,
                      "allwise_p3as_mep", ALLWISE_MEP_COLS, ra, dec, radius)
    if len(mep):
        summary["allwise_catalog_nb_na"] = mep[["nb", "na"]].drop_duplicates().to_dict("records")
    mep["sep"] = sep_arcsec(ra, dec, mep.ra, mep.dec)
    mep["fail"] = quality_flags(mep, False, nb_max)
    mep["survey"] = "AllWISE"
    mep.to_csv(outdir / "allwise_mep_raw.csv", index=False)

    summary["neowise_n_raw"] = int(len(neo))
    summary["allwise_mep_n_raw"] = int(len(mep))
    for lab, df in (("neowise", neo), ("allwise_mep", mep)):
        summary[f"{lab}_n_pass_shared_cuts"] = int((df.fail == "").sum())
        summary[f"{lab}_fail_counts"] = (
            df.fail.str.split(";").explode().loc[lambda s: s != ""].value_counts().to_dict())
        if len(df):
            summary[f"{lab}_median_sep_arcsec"] = float(df.sep.median())
            summary[f"{lab}_nb_counts"] = {int(k): int(v) for k, v in df.nb.value_counts().items()}
    if len(neo):
        summary["neowise_allwise_cntr_counts"] = {
            str(k): int(v) for k, v in neo.allwise_cntr.fillna(-1).astype(np.int64).value_counts().items()}
    if len(mep):
        summary["allwise_mep_cntr_mf_counts"] = {
            str(k): int(v) for k, v in mep.cntr_mf.fillna(-1).astype(np.int64).value_counts().items()}

    rows = []
    for band in ("w1", "w2"):
        for df, mcol, ecol in ((mep, f"{band}mpro_ep", f"{band}sigmpro_ep"),
                               (neo, f"{band}mpro", f"{band}sigmpro")):
            if not len(df):
                continue
            good = (df.fail == "") & df[mcol].notna() & df[ecol].notna()
            b = bin_visits(df.mjd[good].to_numpy(float), df[mcol][good].to_numpy(float))
            b["band"] = band.upper()
            b["survey"] = df.survey.iloc[0]
            rows.append(b)
    binned = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    if len(binned):
        # W1-W2 per visit (match visits by MJD within 5 d)
        binned["mjd"] = binned.mjd.astype(float)
        w1 = binned[binned.band == "W1"].sort_values("mjd")
        w2 = binned[binned.band == "W2"].sort_values("mjd")
        col = pd.merge_asof(w1, w2[["mjd", "mag", "err"]], on="mjd", tolerance=5,
                            direction="nearest", suffixes=("_w1", "_w2")).dropna(subset=["mag_w2"])
        col = pd.DataFrame(dict(mjd=col.mjd, mag=col.mag_w1 - col.mag_w2,
                                err=np.hypot(col.err_w1, col.err_w2), n=col.n,
                                std=np.nan, band="W1-W2", survey=col.survey))
        binned = pd.concat([binned, col], ignore_index=True)
        binned["date"] = pd.to_datetime(binned.mjd - 40587, unit="D").dt.strftime("%Y-%m-%d")
    binned.to_csv(outdir / "wise_binned.csv", index=False)
    out["binned"] = binned
    out["neo"], out["mep"] = neo, mep
    return out


def allwise_neighbours(ra, dec, r_nbr, outdir, summary):
    print("  querying allwise_p3as_psd neighbours ...")
    nb = cone("allwise_p3as_psd", ALLWISE_PSD_COLS, ra, dec, r_nbr)
    nb["sep"] = sep_arcsec(ra, dec, nb.ra, nb.dec)
    nb = nb.sort_values("sep")
    nb.to_csv(outdir / "allwise_neighbours.csv", index=False)
    summary["allwise_neighbours_radius_arcsec"] = r_nbr
    summary["allwise_neighbours"] = nb[["designation", "sep", "w1mpro", "w2mpro", "nb", "na",
                                        "cc_flags", "ext_flg"]].round(3).to_dict("records")
    return nb


# --------------------------------------------------------------------------- ZTF
def ztf_lightcurve(ra, dec, radius, outdir, summary, use_cache=False):
    res = {}
    for band in ("g", "r", "i"):
        cache = outdir / f"ztf_{band}_raw.csv"
        if use_cache and cache.exists():
            print(f"  using cached {cache.name}")
            df = pd.read_csv(cache)
            df = df.drop(columns=[c for c in ("sep",) if c in df.columns])
            summary[f"ztf_{band}_n_raw"] = int(len(df))
            if len(df):
                df["sep"] = sep_arcsec(ra, dec, df.ra, df.dec)
                summary[f"ztf_{band}_mjd_range"] = [float(df.mjd.min()), float(df.mjd.max())]
            res[band] = df
            continue
        params = {"POS": f"CIRCLE {ra:.7f} {dec:.7f} {radius / 3600.:.7f}",
                  "BANDNAME": band, "FORMAT": "csv"}
        try:
            print(f"  querying ZTF {band} ...")
            r = requests.get(ZTF_URL, params=params, timeout=1200)
            r.raise_for_status()
            df = pd.read_csv(io.StringIO(r.text))
        except Exception as e:
            print(f"  ZTF {band} failed: {e}", file=sys.stderr)
            summary[f"ztf_{band}_error"] = str(e)
            continue
        df.to_csv(outdir / f"ztf_{band}_raw.csv", index=False)
        summary[f"ztf_{band}_n_raw"] = int(len(df))
        if len(df):
            df["sep"] = sep_arcsec(ra, dec, df.ra, df.dec)
            summary[f"ztf_{band}_oids"] = {
                str(o): dict(n=int(len(g)), median_sep=float(g.sep.median()),
                             median_mag=float(g.mag.median()), field=int(g.field.iloc[0]))
                for o, g in df.groupby("oid")}
            summary[f"ztf_{band}_mjd_range"] = [float(df.mjd.min()), float(df.mjd.max())]
        res[band] = df
    return res


# --------------------------------------------------------------------------- plot
def plot(name, wise, ztf, tmark, ztf_radius, outpath, untimely_csv=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    b = wise.get("binned", pd.DataFrame())
    neo, mep = wise.get("neo"), wise.get("mep")
    fig, axes = plt.subplots(4, 1, figsize=(10, 11), sharex=True,
                             gridspec_kw=dict(height_ratios=[1.3, 1.3, 0.9, 1.3]))
    cols = {"W1": "#1f77b4", "W2": "#d62728"}
    for ax, band in zip(axes[:2], ("W1", "W2")):
        mc, ec = f"{band.lower()}mpro", f"{band.lower()}sigmpro"
        for df, m, e, lab in ((neo, mc, ec, "NEOWISE"), (mep, mc + "_ep", ec + "_ep", "AllWISE")):
            if df is None or not len(df):
                continue
            good = (df.fail == "") & df[m].notna()
            ax.plot(df.mjd[good], df[m][good], ".", color="0.75", ms=3, zorder=1,
                    label="single exposures (pass cuts)" if lab == "NEOWISE" else None)
            ax.plot(df.mjd[~good & df[m].notna()], df[m][~good & df[m].notna()], "x",
                    color="0.85", ms=3, zorder=0,
                    label="rejected by cuts" if lab == "NEOWISE" else None)
        if len(b):
            s = b[b.band == band]
            ax.errorbar(s.mjd, s.mag, s.err, fmt="o", color=cols[band], ms=5, capsize=2,
                        zorder=3, label=f"{band} visit median")
        if untimely_csv is not None and Path(untimely_csv).exists():
            u = pd.read_csv(untimely_csv)
            u = u[u.band == int(band[1])]
            ax.errorbar(u.MJDMEAN, u.mag_vega, u.magerr, fmt="s", mfc="none", color="orange",
                        ms=6, capsize=2, zorder=2, label="unTimely (neo7) epoch coadd")
        ax.set_ylabel(f"{band} [Vega mag]")
        ax.invert_yaxis()
        ax.legend(fontsize=7, loc="best")
    ax = axes[2]
    if len(b):
        s = b[b.band == "W1-W2"]
        ax.errorbar(s.mjd, s.mag, s.err, fmt="o", color="k", ms=4, capsize=2)
    ax.set_ylabel("W1 - W2 [mag]")
    ax = axes[3]
    zc = {"g": "#2ca02c", "r": "#d62728", "i": "#8c564b"}
    any_ztf = False
    for band, df in ztf.items():
        if df is None or not len(df):
            continue
        g = df[df.catflags == 0]
        for k, (oid, gg) in enumerate(g.groupby("oid")):
            ax.errorbar(gg.mjd, gg.mag, gg.magerr, fmt=".", ms=3, color=zc[band],
                        alpha=0.6 if k == 0 else 0.3, elinewidth=0.5,
                        label=f"ZTF {band}" if k == 0 else None)
            any_ztf = True
    if any_ztf:
        ax.invert_yaxis()
        ax.legend(fontsize=7)
    else:
        ax.text(0.5, 0.5, f"no ZTF DR lightcurve points within {ztf_radius}\"",
                transform=ax.transAxes, ha="center")
    ax.set_ylabel("ZTF [AB mag]")
    ax.set_xlabel("MJD")
    for ax in axes:
        if tmark is not None:
            ax.axvline(tmark, color="m", ls="--", lw=1)
        ax.axvline(60535, color="0.5", ls=":", lw=1)  # NEOWISE end (2024-08-08)
        ax.grid(alpha=0.3)
    axes[-1].set_xlim(55100, max(60650, (tmark or 0) + 150))
    axes[0].set_title(f"{name}  (dashed: outburst/discovery; dotted: NEOWISE end 2024-08)")
    # secondary year axis
    sec = axes[0].secondary_xaxis("top", functions=(lambda m: 1858.87 + m / 365.25,
                                                     lambda y: (y - 1858.87) * 365.25))
    sec.set_xlabel("year")
    fig.tight_layout()
    fig.savefig(outpath, dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------- main
def run(name, ra, dec, tmark=None, radius=3.0, ztf_radius=1.5, nbr_radius=10.0, nb_max=2,
        use_cache=False):
    outdir = ROOT / "data" / name
    outdir.mkdir(parents=True, exist_ok=True)
    (ROOT / "figures").mkdir(exist_ok=True)
    summary = dict(name=name, ra=ra, dec=dec, wise_radius_arcsec=radius,
                   ztf_radius_arcsec=ztf_radius, nb_max=nb_max, outburst_mjd=tmark)
    print(f"[{name}] RA={ra} Dec={dec}")
    wise = {}
    try:
        wise = wise_lightcurve(name, ra, dec, radius, nb_max, outdir, summary, use_cache)
    except Exception as e:
        summary["wise_error"] = str(e)
        print(f"  WISE failed: {e}", file=sys.stderr)
    try:
        allwise_neighbours(ra, dec, nbr_radius, outdir, summary)
    except Exception as e:
        summary["allwise_neighbours_error"] = str(e)
    ztf = ztf_lightcurve(ra, dec, ztf_radius, outdir, summary, use_cache)
    # unTimely light curve (if scripts/get_untimely.py has been run for this target)
    plot(name, wise, ztf, tmark, ztf_radius, ROOT / "figures" / f"{name}_lc.png",
         untimely_csv=outdir / "untimely_lc.csv")
    with open(outdir / "summary.json", "w") as f:
        json.dump(summary, f, indent=1, default=str)
    if "binned" in wise and len(wise["binned"]):
        print(wise["binned"].round(3).to_string())
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name")
    p.add_argument("--ra", type=float)
    p.add_argument("--dec", type=float)
    p.add_argument("--tmark", type=float, help="outburst MJD to mark")
    p.add_argument("--targets", help="CSV with name,ra_deg,dec_deg,outburst_mjd")
    p.add_argument("--radius", type=float, default=3.0, help="WISE match radius [arcsec]")
    p.add_argument("--ztf-radius", type=float, default=1.5, help="ZTF match radius [arcsec]")
    p.add_argument("--nbr-radius", type=float, default=10.0, help="AllWISE neighbour radius [arcsec]")
    p.add_argument("--nb-max", type=int, default=2)
    p.add_argument("--use-cache", action="store_true",
                   help="re-use raw WISE tables already downloaded to data/<name>/")
    a = p.parse_args()
    kw = dict(radius=a.radius, ztf_radius=a.ztf_radius, nbr_radius=a.nbr_radius, nb_max=a.nb_max,
              use_cache=a.use_cache)
    if a.targets:
        t = pd.read_csv(a.targets)
        for _, row in t.iterrows():
            run(row["name"], row.ra_deg, row.dec_deg, row.get("outburst_mjd"), **kw)
    else:
        run(a.name, a.ra, a.dec, a.tmark, **kw)


if __name__ == "__main__":
    main()
