#!/usr/bin/env python
"""Completeness (injection-recovery) and false-positive null tests for the stage-1 slow-riser search.

DATA STATEMENT. Every light curve used here is a real, drift-corrected NEOWISE visit light curve
from data/m31/visits_corrected.parquet. The ONLY synthetic element in this script is an injected
model brightening (a piecewise-linear ramp in magnitude) that is ADDED to those real light curves
for the injection-recovery test. The injected light curves are not observations and are never
written out as such. The null tests use the real light curves only (unchanged, or with their
time order reversed).

1. Injection-recovery
   Hosts: sources with >= 14 visits in both W1 and W2 that are not stage-1 candidates
   (source_metrics_corr.parquet slow_riser == False), binned by W1 median magnitude.
   Up to N_HOST hosts per bin are drawn at random with numpy seed SEED.
   Model (added in magnitudes to the visit medians; visit errors unchanged):
       dm(t) = 0                          t < t_start
             = -A (t - t_start) / D       t_start <= t <= t_end
             = -A                         t > t_end         (plateau)
   with t_end = last NEOWISE visit (family "end2024") or t_end = 2020.5 (family "end2020",
   J0046-like: rise then plateau). t_start = t_end - D. Same shape in W1 and W2,
   W2 amplitude = 1.0 x or 1.3 x the W1 amplitude.
   Metrics and cuts are those of select_risers.py (DELTA_MIN, RHO_MIN, RMS_FRAC, MIN_VISITS,
   slope/err <= -5), applied in both bands. The metric code below is a vectorised copy of
   select_risers.metrics(); main() checks it against source_metrics_corr.parquet before use.
2. Known events: AT 2025abao, AT 2019zhd, M31-LRN-2015.
3. Null tests on all 20,311 sources with >= 14 visits in both bands:
   (a) time-reversed: the visit mag (and err) sequence of each band is reversed, visit times kept;
   (b) mirrored "slow fader" cuts on the real data.
Outputs: data/m31/completeness.csv, data/m31/null_tests.json, figures/completeness.png,
         figures/completeness_grid.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from select_risers import DELTA_MIN, RHO_MIN, RMS_FRAC, MIN_VISITS  # noqa: E402

D = ROOT / "data" / "m31"
FIG = ROOT / "figures"
SEED = 20261206
N_HOST = 400
AMPS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0]
DURS = [2, 4, 6, 8, 10]
W2_RATIOS = [1.0, 1.3]
MAG_BINS = [(8, 11), (11, 12), (12, 13), (13, 14), (14, 15), (15, 16)]
T_END_2020 = 2020.5
SLOPE_SIG = 5.0
INJ_NOTE = ("Injected signals are a synthetic piecewise-linear model added (in magnitudes) to REAL "
            "drift-corrected NEOWISE visit light curves; visit errors are unchanged. No light curve "
            "here is a simulated observation.")


def mjd2yr(mjd):
    return 2000.0 + (np.asarray(mjd) - 51544.5) / 365.25


# ---------------------------------------------------------------- vectorised metrics
def build(vis: pd.DataFrame, band: str, cntrs: np.ndarray):
    """Group the band's visits of `cntrs` by visit count -> list of (row_index, t[yr from 58000], mjd, y, e)."""
    v = vis[(vis.band == band) & vis.cntr.isin(cntrs)].sort_values(["cntr", "mjd"])
    pos = pd.Series(np.arange(len(cntrs)), index=cntrs)
    groups = []
    for n, s in v.groupby(v.groupby("cntr").mjd.transform("size")):
        c = s.cntr.to_numpy().reshape(-1, n)[:, 0]
        mjd = s.mjd.to_numpy().reshape(-1, n)
        groups.append(dict(idx=pos.loc[c].to_numpy(), mjd=mjd, t=(mjd - 58000.0) / 365.25,
                           y=s.mag.to_numpy().reshape(-1, n), e=s.err.to_numpy().reshape(-1, n)))
    return groups


def metrics_arr(t, y, e):
    """Same quantities as select_risers.metrics() for an (H, n) block."""
    w = 1.0 / e ** 2
    S, St, Stt = w.sum(1), (w * t).sum(1), (w * t * t).sum(1)
    Sy, Sty = (w * y).sum(1), (w * t * y).sum(1)
    det = S * Stt - St ** 2
    b1 = (S * Sty - St * Sy) / det
    b0 = (Stt * Sy - St * Sty) / det
    slope_err = np.sqrt(S / det)
    res = y - (b0[:, None] + b1[:, None] * t)
    rt, ry = rankdata(t, axis=1), rankdata(y, axis=1)
    rt -= rt.mean(1, keepdims=True); ry -= ry.mean(1, keepdims=True)
    rho = (rt * ry).sum(1) / np.sqrt((rt ** 2).sum(1) * (ry ** 2).sum(1))
    delta = np.median(y[:, -4:], 1) - np.median(y[:, :4], 1)
    return dict(slope=b1, slope_err=slope_err, rho=rho, delta=delta, resid_rms=res.std(1),
                n=np.full(len(y), y.shape[1]))


def passes(m, fader=False):
    s = 1.0 if fader else -1.0
    return ((m["n"] >= MIN_VISITS) & (s * m["delta"] >= DELTA_MIN) & (s * m["slope"] / m["slope_err"] >= SLOPE_SIG)
            & (s * m["rho"] >= RHO_MIN) & (m["resid_rms"] <= RMS_FRAC * np.abs(m["delta"])))


def band_pass(groups, nsrc, dm_fun=None, reverse=False, fader=False, keep=None):
    out = np.zeros(nsrc, bool)
    for g in groups:
        y, e = g["y"], g["e"]
        if reverse:
            y, e = y[:, ::-1], e[:, ::-1]
        if dm_fun is not None:
            y = y + dm_fun(mjd2yr(g["mjd"]))
        m = metrics_arr(g["t"], y, e)
        out[g["idx"]] = passes(m, fader)
        if keep is not None:
            for k in m:
                keep[k][g["idx"]] = m[k]
    return out


def ramp(A, Dur, t_end):
    t0 = t_end - Dur
    return lambda yr: -A * np.clip((yr - t0) / Dur, 0.0, 1.0)


def thresh(a, f, level):
    """Smallest A where recovered fraction first reaches `level` (linear interpolation); nan if never."""
    a, f = np.asarray(a), np.asarray(f)
    k = np.nonzero(f >= level)[0]
    if not len(k):
        return np.nan
    k = k[0]
    if k == 0:
        return float(a[0])
    return float(a[k - 1] + (level - f[k - 1]) * (a[k] - a[k - 1]) / (f[k] - f[k - 1]))


# ---------------------------------------------------------------- main
def main():
    vis = pd.read_parquet(D / "visits_corrected.parquet")
    sm = pd.read_parquet(D / "source_metrics_corr.parquet")
    aw = pd.read_parquet(D / "allwise_psd.parquet")
    t_last_mjd = float(vis.mjd.max())
    T_END_LAST = float(mjd2yr(t_last_mjd))

    # --- check the vectorised metrics against select_risers.py output on all eligible sources
    full = sm[(sm.w1_n_visits >= MIN_VISITS) & (sm.w2_n_visits >= MIN_VISITS)].reset_index(drop=True)
    cn = full.cntr.to_numpy()
    g1, g2 = build(vis, "W1", cn), build(vis, "W2", cn)
    chk = {b: {k: np.full(len(cn), np.nan) for k in ("slope", "slope_err", "rho", "delta", "resid_rms", "n")}
           for b in ("w1", "w2")}
    p_real = band_pass(g1, len(cn), keep=chk["w1"]) & band_pass(g2, len(cn), keep=chk["w2"])
    maxdiff = {f"{b}_{k}": float(np.nanmax(np.abs(chk[b][k] - full[f"{b}_{k}"].to_numpy())))
               for b in ("w1", "w2") for k in ("slope", "slope_err", "rho", "delta", "resid_rms")}
    n_real = int(p_real.sum())
    assert n_real == int(full.slow_riser.sum()) == 5, (n_real, int(full.slow_riser.sum()))
    assert max(maxdiff.values()) < 1e-6, maxdiff
    print(f"metric check: {len(cn)} sources, {n_real} risers reproduced, max |diff| = {max(maxdiff.values()):.1e}")

    # --- null tests
    rev = band_pass(g1, len(cn), reverse=True) & band_pass(g2, len(cn), reverse=True)
    fad = band_pass(g1, len(cn), fader=True) & band_pass(g2, len(cn), fader=True)
    rev_fader = band_pass(g1, len(cn), reverse=True, fader=True) & band_pass(g2, len(cn), reverse=True, fader=True)
    def lst(mask):
        r = full[mask]
        return [dict(cntr=int(c), designation=d, w1_mag_med=round(float(a), 3), w1_delta=round(float(b), 3),
                     w2_delta=round(float(x), 3)) for c, d, a, b, x in
                zip(r.cntr, r.designation, r.w1_mag_med, r.w1_delta, r.w2_delta)]
    null = dict(
        note="Real data only. No injected signal is used in the null tests.",
        n_sources=int(len(cn)),
        real_slow_risers=n_real,
        time_reversed_risers=dict(count=int(rev.sum()), sources=lst(rev),
                                  method="W1 and W2 visit mag and err sequences reversed per source, visit times kept, "
                                         "identical slow-riser cuts"),
        slow_faders_real=dict(count=int(fad.sum()), sources=lst(fad),
                              method="delta >= +0.3, rho >= +0.7, slope/err >= +5, resid_rms <= 0.3 |delta|, "
                                     ">= 14 visits, both bands"),
        time_reversed_faders_check=dict(count=int(rev_fader.sum()),
                                        method="mirrored fader cuts on the time-reversed light curves; "
                                               "should equal the real slow-riser count"),
        overlap_reversed_and_faders=int((rev & fad).sum()),
    )

    # --- known events
    def nearest(ra, dec):
        sep = np.hypot((aw.ra - ra) * np.cos(np.radians(dec)), aw.dec - dec) * 3600
        i = int(np.argmin(sep))
        c = int(aw.cntr.iloc[i])
        r = sm[sm.cntr == c]
        rec = dict(nearest_allwise_cntr=c, designation=str(aw.designation.iloc[i]),
                   sep_arcsec=round(float(sep.iloc[i]), 2),
                   n_allwise_within_2arcsec=int((sep <= 2).sum()))
        if len(r):
            r = r.iloc[0]
            rec.update({k: (None if pd.isna(r[k]) else round(float(r[k]), 4)) for k in
                        ("w1_n_visits", "w1_mag_med", "w1_delta", "w1_rho", "w2_n_visits", "w2_mag_med", "w2_delta", "w2_rho")})
            rec["slow_riser"] = bool(r.slow_riser)
        return rec
    known = {
        "AT 2025abao": nearest(9.702583, 40.768778),
        "AT 2019zhd": nearest(10.157937, 40.581347),
        "M31-LRN-2015": nearest(10.533292, 40.916972),
    }
    known["AT 2025abao"]["passes_in_this_rerun"] = bool(p_real[full.cntr.to_numpy() == 98140801351028317].any())
    for name, sub in (("AT 2019zhd", "AT2019zhd"), ("M31-LRN-2015", "M31LRN2015")):
        f = ROOT / "data" / sub / "neowise_raw.csv"
        if f.exists():
            x = pd.read_csv(f)
            known[name]["neowise_detections_within_3arcsec"] = int(len(x))
            known[name]["neowise_det_mjd_range"] = [round(float(x.mjd.min()), 1), round(float(x.mjd.max()), 1)]
            known[name]["neowise_det_w1_range"] = [round(float(x.w1mpro.min()), 2), round(float(x.w1mpro.max()), 2)]
            known[name]["neowise_det_allwise_cntr_all_missing"] = bool(x.allwise_cntr.isna().all())
    known["AT 2019zhd"]["outburst_peak_mjd"] = 58892.0
    known["M31-LRN-2015"]["outburst_peak_mjd"] = 57043.7
    known["M31-LRN-2015"]["neowise_visits_before_outburst"] = int(
        vis[vis.mjd < 57035].groupby("ep").ngroups)
    null["known_events"] = known

    # --- injection-recovery
    hosts_all = full[~full.slow_riser.astype(bool)].copy()
    rng = np.random.default_rng(SEED)
    rows = []
    host_counts = {}
    for lo, hi in MAG_BINS:
        pool = hosts_all[(hosts_all.w1_mag_med >= lo) & (hosts_all.w1_mag_med < hi)]
        pick = pool.cntr.to_numpy()
        if len(pick) > N_HOST:
            pick = np.sort(rng.choice(pick, N_HOST, replace=False))
        host_counts[f"{lo}-{hi}"] = dict(available=int(len(pool)), used=int(len(pick)))
        h1, h2 = build(vis, "W1", pick), build(vis, "W2", pick)
        base = band_pass(h1, len(pick)) & band_pass(h2, len(pick))
        for fam, t_end in (("end2024", T_END_LAST), ("end2020", T_END_2020)):
            for Dur in DURS:
                for A in AMPS:
                    p1 = band_pass(h1, len(pick), dm_fun=ramp(A, Dur, t_end))
                    for r2 in W2_RATIOS:
                        p2 = band_pass(h2, len(pick), dm_fun=ramp(A * r2, Dur, t_end))
                        rec = p1 & p2
                        rows.append(dict(family=fam, t_end_yr=round(t_end, 3), D_yr=Dur, A_w1=A, w2_ratio=r2,
                                         A_w2=round(A * r2, 3), mag_bin=f"{lo}-{hi}", n_hosts=len(pick),
                                         n_recovered=int(rec.sum()), frac=float(rec.mean()),
                                         frac_w1_only=float(p1.mean()), frac_w2_only=float(p2.mean()),
                                         n_host_pass_no_injection=int(base.sum())))
        print(f"bin {lo}-{hi}: {len(pick)} hosts")
    comp = pd.DataFrame(rows)
    with open(D / "completeness.csv", "w") as fh:
        fh.write("# " + INJ_NOTE + "\n")
        fh.write(f"# hosts: real non-candidate M31 sources, >=14 visits in W1 and W2; up to {N_HOST} per W1 "
                 f"median-mag bin, numpy default_rng seed {SEED}\n")
        comp.to_csv(fh, index=False)

    # thresholds
    th = []
    for (fam, Dur, r2, mb), s in comp.groupby(["family", "D_yr", "w2_ratio", "mag_bin"]):
        s = s.sort_values("A_w1")
        th.append(dict(family=fam, D_yr=Dur, w2_ratio=r2, mag_bin=mb,
                       A50=thresh(s.A_w1, s.frac, 0.5), A90=thresh(s.A_w1, s.frac, 0.9),
                       frac_at_1mag=float(s.frac.iloc[-1])))
    th = pd.DataFrame(th)
    th.to_csv(D / "completeness_thresholds.csv", index=False)

    null["injection"] = dict(note=INJ_NOTE, seed=SEED, n_host_max_per_bin=N_HOST, hosts=host_counts,
                             t_end_last_visit_yr=round(T_END_LAST, 3), t_end_2020_yr=T_END_2020,
                             grid=dict(A=AMPS, D=DURS, w2_ratio=W2_RATIOS))
    null["metric_check_max_abs_diff"] = maxdiff
    (D / "null_tests.json").write_text(json.dumps(null, indent=2))

    plot(comp, th)
    pd.set_option("display.width", 200)
    print(json.dumps({k: v for k, v in null.items() if k not in ("injection",)}, indent=1, default=str)[:6000])
    print(th[th.w2_ratio == 1.0].pivot_table(index=["family", "D_yr"], columns="mag_bin", values=["A50", "A90"]).round(2))
    print(th[th.w2_ratio == 1.3].pivot_table(index=["family", "D_yr"], columns="mag_bin", values=["A50", "A90"]).round(2))


BLUES = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96", "#0e3d7e"]
MARKS = ["o", "s", "^", "D", "v", "P"]


def plot(comp, th):
    bins = [f"{lo}-{hi}" for lo, hi in MAG_BINS]
    fams = [("end2024", "rise ends at last NEOWISE visit (2024.6)"),
            ("end2020", "rise ends 2020.5, then plateau (J0046-like)")]
    fig, ax = plt.subplots(2, 5, figsize=(17, 7.2), sharex=True, sharey=True)
    for i, (fam, ftxt) in enumerate(fams):
        for j, Dur in enumerate(DURS):
            a = ax[i, j]
            for k, mb in enumerate(bins):
                s = comp[(comp.family == fam) & (comp.D_yr == Dur) & (comp.mag_bin == mb) & (comp.w2_ratio == 1.0)]
                a.plot(s.A_w1, s.frac, "-", marker=MARKS[k], ms=5, lw=2, color=BLUES[k], label=f"W1 {mb}")
            a.axhline(0.5, color="0.6", lw=0.8, ls=":"); a.axhline(0.9, color="0.6", lw=0.8, ls=":")
            a.grid(alpha=0.25, lw=0.6)
            a.set_title(f"D = {Dur} yr", fontsize=10)
            if j == 0:
                a.set_ylabel(f"{ftxt}\nrecovered fraction", fontsize=9)
            if i == 1:
                a.set_xlabel("injected amplitude A in W1 [mag]")
    ax[0, 0].set_ylim(-0.03, 1.03)
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, title="host W1 median magnitude [mag]", fontsize=9, title_fontsize=9, loc="lower center",
               ncol=6, frameon=False)
    fig.suptitle("Slow-riser search completeness: linear ramps injected into real M31 NEOWISE light curves "
                 "(W2 amplitude = W1 amplitude; synthetic signal on real data)", fontsize=11)
    fig.tight_layout(rect=(0, 0.07, 1, 0.96))
    fig.savefig(FIG / "completeness.png", dpi=140)
    plt.close(fig)

    # grid: recovered fraction heatmaps, rows = family x W2 ratio, cols = D, y = mag bin, x = A
    fig, ax = plt.subplots(4, 5, figsize=(17, 11), sharex=True, sharey=True)
    combos = [(f, r) for f, _ in fams for r in W2_RATIOS]
    for i, (fam, r2) in enumerate(combos):
        for j, Dur in enumerate(DURS):
            a = ax[i, j]
            s = comp[(comp.family == fam) & (comp.D_yr == Dur) & (comp.w2_ratio == r2)]
            M = s.pivot(index="mag_bin", columns="A_w1", values="frac").loc[bins]
            im = a.imshow(M.values, origin="lower", cmap="Blues", vmin=0, vmax=1, aspect="auto")
            for (yy, xx), val in np.ndenumerate(M.values):
                a.text(xx, yy, f"{val:.2f}", ha="center", va="center", fontsize=6.5,
                       color="white" if val > 0.6 else "black")
            a.set_xticks(range(len(AMPS))); a.set_xticklabels([str(x) for x in AMPS], fontsize=7)
            a.set_yticks(range(len(bins))); a.set_yticklabels(bins, fontsize=7)
            if i == 0:
                a.set_title(f"D = {Dur} yr", fontsize=10)
            if j == 0:
                a.set_ylabel(f"{'end 2024.6' if fam == 'end2024' else 'end 2020.5'}, A(W2)={r2}xA(W1)\nhost W1 median [mag]",
                             fontsize=8)
            if i == 3:
                a.set_xlabel("A in W1 [mag]")
    fig.colorbar(im, ax=ax, shrink=0.5, label="recovered fraction")
    fig.suptitle("Recovered fraction per (A, D, family, W2/W1 amplitude ratio, host magnitude). "
                 "Synthetic ramps injected into real NEOWISE light curves.", fontsize=11)
    fig.savefig(FIG / "completeness_grid.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
