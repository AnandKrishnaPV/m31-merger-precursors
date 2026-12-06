#!/usr/bin/env python
"""Two-panel figure for a stage-1 candidate: WISE visit medians (+unTimely) and ZTF optical
(DR light curve + ALeRCE alert 'magpsf_corr' total-flux magnitudes). Real archival data only."""
import glob, json, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
name = sys.argv[1]
D = ROOT / "data" / name
yr = lambda mjd: 2000 + (np.asarray(mjd) - 51544.5) / 365.25
w = pd.read_csv(D / "wise_binned.csv")
fig, ax = plt.subplots(2, 1, figsize=(9, 7.5), sharex=True)
# AllWISE 2010-11 visits from the per-target cone; NEOWISE 2014-24 from the drift-corrected
# M31-wide visit table (scripts/drift_correction.py), matched by AllWISE cntr.
aw = pd.read_parquet(ROOT / "data/m31/allwise_psd.parquet")
ra0, dec0 = float(sys.argv[2]), float(sys.argv[3])
sep = np.hypot((aw.ra - ra0) * np.cos(np.radians(dec0)), aw.dec - dec0) * 3600
cntr = int(aw.cntr.iloc[int(np.argmin(sep))])
vc = pd.read_parquet(ROOT / "data/m31/visits_corrected.parquet")
vc = vc[vc.cntr == cntr]
for band, c in (("W1", "C0"), ("W2", "C3")):
    s = w[(w.band == band) & (w.survey == "AllWISE")]
    ax[0].errorbar(yr(s.mjd), s.mag, s.err, fmt="o", c=c, ms=4, mfc="none")
    s = vc[vc.band == band]
    ax[0].errorbar(yr(s.mjd), s.mag, s.err, fmt="o", c=c, ms=4,
                   label=f"{band} visit median (AllWISE open; NEOWISE drift-corrected)")
u = D / "untimely_lc.csv"
if u.exists():
    ut = pd.read_csv(u)
    for b, c in ((1, "C0"), (2, "C3")):
        s = ut[ut.band == b]
        ax[0].plot(yr(s.MJDMEAN), s.mag_vega, "s", mfc="none", c=c, ms=7, alpha=.6,
                   label="unTimely" if b == 1 else None)
ax[0].invert_yaxis(); ax[0].set_ylabel("WISE [Vega mag]"); ax[0].legend(fontsize=8)
for b, c in (("g", "C2"), ("r", "C3"), ("i", "C5")):
    f = D / f"ztf_{b}_raw.csv"
    if f.exists():
        z = pd.read_csv(f)
        if "catflags" in z: z = z[z.catflags == 0]
        ax[1].errorbar(yr(z.mjd), z.mag, z.magerr, fmt=".", c=c, ms=2, alpha=.5, label=f"ZTF DR {b}")
al = []
for f in glob.glob(str(D / "alerce" / "*_detections.json")):
    al.append(pd.DataFrame(json.load(open(f))))
if al:
    a = pd.concat(al).drop_duplicates("candid") if "candid" in al[0] else pd.concat(al)
    a = a[a.magpsf_corr.notna()]
    for fid, c in ((1, "C2"), (2, "C3")):
        s = a[(a.fid == fid) & (a.mjd > 60968)]
        if len(s):
            ax[1].errorbar(yr(s.mjd), s.magpsf_corr, s.sigmapsf_corr, fmt="d", c=c, ms=4, mec="k",
                           label=f"ZTF alerts {'gr'[fid-1]} (ALeRCE, after DR end)")
ax[1].invert_yaxis(); ax[1].set_ylabel("ZTF [AB mag]"); ax[1].set_xlabel("year"); ax[1].legend(fontsize=8)
for a_ in ax: a_.grid(alpha=.3)
ax[0].set_title(name.replace("_", " "))
fig.tight_layout(); out = ROOT / "figures" / f"{name}_full.png"; fig.savefig(out, dpi=130); print(out)
