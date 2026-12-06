#!/usr/bin/env python
"""Per-visit, brightness-dependent NEOWISE zero-point correction from a stable-source ensemble.

Method
  * Input: data/m31/visits.parquet (visit medians from select_risers.py, real NEOWISE data).
  * Ensemble: sources with >= 18 visits in the band, excluding stage-1 slow risers.
  * Each visit is assigned a survey epoch index ep = round((mjd - 56670) / 182.6).
    (M31 is visited within a few days per season, so one index covers the whole field.)
  * Residual = visit mag - that source's median mag.
  * Offset(ep, mag) = median residual of ensemble sources in a 0.5 mag bin of median magnitude,
    using only bins with >= MIN_N sources and only the calibration range (W1 <= 15, W2 <= 14),
    where the offsets behave like a zero-point drift. Fainter bins show detection (Eddington)
    bias of opposite sign and are not used.
  * Corrected mag = mag - Offset(ep, median mag of the source), interpolated in magnitude;
    sources outside the calibration range get the nearest valid bin and drift_extrap = True.
  * The correction is a relative one: it removes common-mode trends, not absolute calibration.
Outputs: data/m31/visits_corrected.parquet, data/m31/drift_offsets.csv, figures/drift_offsets.png
"""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]; D = ROOT / "data/m31"
MIN_N, MIN_VIS = 200, 18
RANGE = {"W1": (8.0, 15.0), "W2": (8.0, 14.0)}

v = pd.read_parquet(D / "visits.parquet")
m = pd.read_parquet(D / "source_metrics.parquet")
v["ep"] = np.round((v.mjd - 56670) / 182.6).astype(int)
v["src_med"] = v.groupby(["cntr", "band"]).mag.transform("median")
v["nvis"] = v.groupby(["cntr", "band"]).mag.transform("size")
risers = set(m.loc[m.slow_riser, "cntr"])

rows = []
for band, (lo, hi) in RANGE.items():
    e = v[(v.band == band) & (v.nvis >= MIN_VIS) & ~v.cntr.isin(risers)].copy()
    e["res"] = e.mag - e.src_med
    edges = np.arange(lo, hi + 0.01, 0.5)
    e["bin"] = pd.cut(e.src_med, edges)
    g = e.groupby(["ep", "bin"], observed=True).res.agg(["median", "size"]).reset_index()
    nsrc = e.groupby("bin", observed=True).cntr.nunique()
    nsrc = {b.mid: int(n) for b, n in nsrc.items()}
    g["mag_c"] = g.bin.apply(lambda b: b.mid).astype(float)
    g["nsrc_bin"] = g.mag_c.map(nsrc).astype(int)
    g = g[g.nsrc_bin >= MIN_N]
    g["band"] = band
    rows.append(g.drop(columns="bin"))
off = pd.concat(rows, ignore_index=True).rename(columns={"median": "offset", "size": "n_visits"})
off.to_csv(D / "drift_offsets.csv", index=False)

def offset_for(band, ep, mag):
    o = off[(off.band == band) & (off.ep == ep)].sort_values("mag_c")
    if not len(o):
        return np.nan, True
    lo, hi = o.mag_c.min(), o.mag_c.max()
    return float(np.interp(mag, o.mag_c, o.offset)), bool(mag < lo or mag > hi)

out = []
for (band, ep), s in v.groupby(["band", "ep"]):
    o = off[(off.band == band) & (off.ep == ep)].sort_values("mag_c")
    s = s.copy()
    if len(o):
        s["drift"] = np.interp(s.src_med, o.mag_c, o.offset)
        s["drift_extrap"] = (s.src_med < o.mag_c.min()) | (s.src_med > o.mag_c.max())
    else:
        s["drift"] = np.nan; s["drift_extrap"] = True
    out.append(s)
vc = pd.concat(out, ignore_index=True)
vc["mag_raw"] = vc.mag
vc["mag"] = vc.mag_raw - vc.drift.fillna(0.0)
vc.drop(columns=["nvis"]).to_parquet(D / "visits_corrected.parquet", index=False)

fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for a, band in zip(ax, ("W1", "W2")):
    o = off[off.band == band]
    for mc, s in o.groupby("mag_c"):
        a.plot(s.ep * 0.5 + 2014.0, s.offset, "-o", ms=3, label=f"{mc:.2f}")
    a.set_title(f"{band}: ensemble offset per visit"); a.set_xlabel("year"); a.grid(alpha=.3)
    a.legend(fontsize=6, ncol=2, title="median mag", title_fontsize=7)
ax[0].set_ylabel("median residual [mag] (positive = fainter)")
fig.tight_layout(); fig.savefig(ROOT / "figures/drift_offsets.png", dpi=130)
print(off.groupby("band").agg(n_bins=("mag_c", "nunique"), min=("offset", "min"), max=("offset", "max")))
print("visits corrected:", int(vc.drift.notna().sum()), "of", len(vc), "; extrapolated:", int(vc.drift_extrap.sum()))
