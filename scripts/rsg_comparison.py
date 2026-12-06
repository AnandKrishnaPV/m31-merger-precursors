#!/usr/bin/env python
"""How unusual is a slow mid-IR riser among M31 red supergiants?
Comparison sample: Ren et al. 2021 (ApJ 907, 18) M31/M33 RSG sample, positions from SIMBAD
(Harvard mirror, ident '[RJY2021]%'), matched to AllWISE sources with NEOWISE metrics
(data/m31/source_metrics.parquet) within 1.5 arcsec. Real archival data only."""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from astropy.coordinates import SkyCoord
import astropy.units as u
import sys; sys.path.insert(0, str(Path(__file__).parent))
from fetch_m31_neowise import in_ellipse

ROOT = Path(__file__).resolve().parents[1]; D = ROOT / "data/m31"
rsg = pd.read_csv(D / "rsg_ren2021_simbad.csv")
rsg = rsg[in_ellipse(rsg.ra.to_numpy(), rsg.dec.to_numpy())].drop_duplicates("main_id")
SFX = "_corr" if "--corrected" in sys.argv else ""
m = pd.read_parquet(D / f"source_metrics{SFX}.parquet"); m = m[m.ra.notna()].reset_index(drop=True)
c1 = SkyCoord(rsg.ra.values * u.deg, rsg.dec.values * u.deg)
c2 = SkyCoord(m.ra.values * u.deg, m.dec.values * u.deg)
idx, sep, _ = c1.match_to_catalog_sky(c2)
rsg["sep"] = sep.arcsec; rsg["mi"] = idx
x = rsg[rsg.sep <= 1.5].merge(m, left_on="mi", right_index=True, suffixes=("_rsg", ""))
x = x.sort_values("sep").drop_duplicates("cntr")
full = x[(x.w1_n_visits >= 14) & (x.w2_n_visits >= 14)].copy()
cand = "J004648.83+420418.2"
c = full[full.designation == cand].iloc[0]
lines = [f"RSGs in ellipse: {len(rsg)}; matched to AllWISE within 1.5\": {len(x)}; "
         f">=14 visits in W1 and W2: {len(full)}"]
for b in ("w1", "w2"):
    lines.append(f"{b}: candidate delta {c[f'{b}_delta']:.3f}, rho {c[f'{b}_rho']:.3f}; "
                 f"RSGs with delta <= candidate: {(full[f'{b}_delta'] <= c[f'{b}_delta']).sum()}; "
                 f"median |delta| {full[f'{b}_delta'].abs().median():.3f}, "
                 f"95th pct |delta| {full[f'{b}_delta'].abs().quantile(.95):.3f}")
both = full[(full.w1_delta <= -0.5) & (full.w2_delta <= -0.5)]
lines.append(f"RSGs brightening >=0.5 mag in both bands: {len(both)}")
lines.append(f"  of which rho <= -0.7 in both: {((both.w1_rho <= -0.7) & (both.w2_rho <= -0.7)).sum()}")
lines.append(f"RSGs passing the full stage-1 slow-riser cut: {int(full.slow_riser.sum())} "
             f"({', '.join(full[full.slow_riser].designation)})")
# Fading counterpart, to check the rise is not just one tail of symmetric noise
lines.append(f"RSGs fading >=0.5 mag in both bands with rho >= +0.7 in both: "
             f"{((full.w1_delta >= .5) & (full.w2_delta >= .5) & (full.w1_rho >= .7) & (full.w2_rho >= .7)).sum()}")
top = full.assign(score=full.w1_delta + full.w2_delta).sort_values("score").head(10)
lines.append("Ten RSGs with the largest W1+W2 brightening:\n" + top[["designation", "main_id", "w1mpro",
             "w1_delta", "w2_delta", "w1_rho", "w2_rho", "w1_resid_rms", "slow_riser"]].round(3).to_string(index=False))
full.to_csv(D / f"rsg_comparison{SFX}.csv", index=False)
txt = "\n".join(lines); (D / f"rsg_comparison_summary{SFX}.txt").write_text(txt); print(txt)

fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
ax[0].scatter(full.w1_delta, full.w2_delta, s=4, c="0.6", label=f"M31 RSGs (Ren+2021), N={len(full)}")
ax[0].scatter(c.w1_delta, c.w2_delta, s=80, c="C3", marker="*", label=cand)
ax[0].axvline(0, c="k", lw=.5); ax[0].axhline(0, c="k", lw=.5)
ax[0].set_xlabel("W1 change 2014→2024 [mag] (neg = brighter)"); ax[0].set_ylabel("W2 change [mag]"); ax[0].legend(fontsize=8)
ax[1].scatter(full.w1_rho, full.w1_delta, s=4, c="0.6")
ax[1].scatter(c.w1_rho, c.w1_delta, s=80, c="C3", marker="*")
ax[1].set_xlabel("W1 Spearman rho (time vs mag)"); ax[1].set_ylabel("W1 change [mag]")
for a in ax: a.grid(alpha=.3)
fig.tight_layout(); fig.savefig(ROOT / f"figures/rsg_comparison{SFX}.png", dpi=130)
