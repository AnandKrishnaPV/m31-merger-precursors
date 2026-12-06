#!/usr/bin/env python
"""Stage-1 slow-riser search in the M31 disk from NEOWISE-R catalog photometry.

Input (all real archival data, see fetch_m31_neowise.py / fetch_m31_allwise.py):
  data/m31/neowise/*.parquet    single-exposure detections, quality-cut, allwise_cntr > 0
  data/m31/allwise_psd.parquet  AllWISE catalog (2010-11 mean mags, flags)

Steps
  1. Keep detections with r_allwise <= 2" and a profile-fit error in the band.
  2. Group per AllWISE source and band into 6-month visits (gap > 100 d);
     visit value = median mag, error = 1.2533 * std / sqrt(n) (error of a median), floor 0.01.
  3. Per source/band metrics over the NEOWISE visits (2014-2024):
       slope      weighted linear fit, mag/yr (negative = brightening), and its error
       rho        Spearman rank correlation of mag with time
       delta      median(last 4 visits) - median(first 4 visits)
       resid_rms  rms about the linear fit
       chi2_lin   reduced chi2 about the linear fit
  4. Slow-riser selection (both W1 and W2 must pass):
       n_visits >= 14, delta <= -DELTA_MIN, slope/err <= -5, rho <= -RHO_MIN,
       resid_rms <= RMS_FRAC * |delta|   (rejects large-amplitude pulsators)
  5. Write metrics for every source, the candidate list, and a check on AT 2025abao.

Thresholds are fixed up front (no tuning on the candidate list); Bao is the recovery test.
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "m31"
DELTA_MIN, RHO_MIN, RMS_FRAC, MIN_VISITS = 0.3, 0.7, 0.3, 14
BAO = dict(name="AT2025abao", ra=9.702583, dec=40.768778)


def load():
    cols = ["mjd", "w1mpro", "w1sigmpro", "w2mpro", "w2sigmpro", "allwise_cntr", "r_allwise"]
    d = pd.concat([pd.read_parquet(f, columns=cols) for f in sorted(glob.glob(str(OUT / "neowise/*.parquet")))],
                  ignore_index=True)
    d = d[d.r_allwise <= 2.0]
    d["allwise_cntr"] = d.allwise_cntr.astype(np.int64)
    return d


def visits(d: pd.DataFrame, band: str) -> pd.DataFrame:
    m, e = f"{band}mpro", f"{band}sigmpro"
    x = d.loc[d[m].notna() & d[e].notna(), ["allwise_cntr", "mjd", m]].sort_values(["allwise_cntr", "mjd"])
    new = (x.allwise_cntr.diff() != 0) | (x.mjd.diff() > 100)
    x["visit"] = new.cumsum()
    g = x.groupby("visit")
    v = pd.DataFrame({"cntr": g.allwise_cntr.first(), "mjd": g.mjd.median(), "mag": g[m].median(),
                      "std": g[m].std(), "n": g[m].size()})
    v = v[v.n >= 3]
    v["err"] = np.maximum(1.2533 * v["std"] / np.sqrt(v.n), 0.01)
    v["band"] = band.upper()
    return v.reset_index(drop=True)


def metrics(v: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cntr, s in v.groupby("cntr", sort=False):
        n = len(s)
        if n < 6:
            continue
        t = (s.mjd.to_numpy() - 58000.0) / 365.25
        y, e = s.mag.to_numpy(), s.err.to_numpy()
        w = 1 / e ** 2
        A = np.vstack([np.ones_like(t), t]).T
        cov = np.linalg.inv(A.T @ (A * w[:, None]))
        b = cov @ (A.T @ (w * y))
        res = y - A @ b
        rows.append(dict(cntr=cntr, n_visits=n, mag_med=float(np.median(y)), slope=b[1],
                         slope_err=np.sqrt(cov[1, 1]), rho=spearmanr(t, y).statistic,
                         delta=float(np.median(y[-4:]) - np.median(y[:4])),
                         resid_rms=float(np.std(res)), chi2_lin=float(np.sum(res ** 2 * w) / (n - 2)),
                         t_first=float(s.mjd.min()), t_last=float(s.mjd.max())))
    return pd.DataFrame(rows)


def main():
    import sys
    corr = "--corrected" in sys.argv          # use drift-corrected visits (drift_correction.py)
    sfx = "_corr" if corr else ""
    d = load()
    print(f"{len(d):,} detections, {d.allwise_cntr.nunique():,} AllWISE sources")
    if corr:
        vis = pd.read_parquet(OUT / "visits_corrected.parquet")
    else:
        vis = pd.concat([visits(d, "w1"), visits(d, "w2")], ignore_index=True)
        vis.to_parquet(OUT / "visits.parquet", index=False)
    m1 = metrics(vis[vis.band == "W1"]).add_prefix("w1_").rename(columns={"w1_cntr": "cntr"})
    m2 = metrics(vis[vis.band == "W2"]).add_prefix("w2_").rename(columns={"w2_cntr": "cntr"})
    m = m1.merge(m2, on="cntr", how="outer")
    aw = pd.read_parquet(OUT / "allwise_psd.parquet")
    m = m.merge(aw, on="cntr", how="left")
    passes = np.ones(len(m), bool)
    for b in ("w1", "w2"):
        passes &= ((m[f"{b}_n_visits"] >= MIN_VISITS) & (m[f"{b}_delta"] <= -DELTA_MIN)
                   & (m[f"{b}_slope"] / m[f"{b}_slope_err"] <= -5) & (m[f"{b}_rho"] <= -RHO_MIN)
                   & (m[f"{b}_resid_rms"] <= RMS_FRAC * m[f"{b}_delta"].abs()))
    m["slow_riser"] = passes.fillna(False) if hasattr(passes, "fillna") else passes
    m.to_parquet(OUT / f"source_metrics{sfx}.parquet", index=False)
    cand = m[m.slow_riser].sort_values("w1_delta")
    cand.to_csv(OUT / f"candidates_stage1{sfx}.csv", index=False)

    # Recovery test: the AllWISE source nearest to AT 2025abao
    sep = np.hypot((aw.ra - BAO["ra"]) * np.cos(np.radians(BAO["dec"])), aw.dec - BAO["dec"]) * 3600
    bc = int(aw.cntr.iloc[int(np.argmin(sep))])
    brow = m[m.cntr == bc]
    keep = ["cntr", "designation", "w1_n_visits", "w1_delta", "w1_slope", "w1_rho", "w1_resid_rms",
            "w2_n_visits", "w2_delta", "w2_slope", "w2_rho", "w2_resid_rms", "slow_riser"]
    summary = dict(n_detections=int(len(d)), n_sources_with_lc=int(len(m)),
                   n_sources_w1w2_min_visits=int(((m.w1_n_visits >= MIN_VISITS) & (m.w2_n_visits >= MIN_VISITS)).sum()),
                   n_candidates=int(len(cand)), thresholds=dict(DELTA_MIN=DELTA_MIN, RHO_MIN=RHO_MIN,
                   RMS_FRAC=RMS_FRAC, MIN_VISITS=MIN_VISITS, slope_sigma=-5),
                   bao_allwise_cntr=bc, bao_sep_arcsec=float(sep.min()),
                   bao_metrics=json.loads(brow[keep].to_json(orient="records")))
    (OUT / f"stage1_summary{sfx}.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
