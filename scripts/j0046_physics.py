#!/usr/bin/env python
"""Physical quantities for WISEA J004648.83+420418.2 (M31 red supergiant).

All photometry is archival (NEOWISE visit medians after drift correction, AllWISE,
2MASS PSC, Gaia DR3, ZTF DR). Every blackbody and every extinction curve below is a
MODEL, labelled as such in the outputs.

Constants and their sources
  WISE Vega zero points (Fnu0, constant-Fnu convention) 309.540, 171.787, 31.674, 8.363 Jy
    and the power-law (Fnu ~ nu^-2) zero points 306.682, 170.663, 29.045, 8.284 Jy:
    WISE All-Sky Explanatory Supplement sec. 4.4h, Table 1 (Jarrett et al. 2011, ApJ 735, 112).
  WISE isophotal wavelengths 3.3526, 4.6028, 11.5608, 22.0883 um: Jarrett et al. 2011;
    same values listed by the SVO Filter Profile Service (Rodrigo et al. 2024).
  WISE blackbody colour corrections f_c: Explanatory Supplement sec. 4.4h Table 2
    (from Wright et al. 2010).
  2MASS Vega zero points 1594, 1024, 666.8 Jy (Cohen, Wheaton & Megeath 2003; SVO).
  Gaia DR3 Vega zero points and passbands (Riello et al. 2021; SVO GAIA/GAIA3.*).
  ZTF passbands and effective wavelengths: SVO Palomar/ZTF.{g,r,i} (Bellm et al. 2019 system).
  M31 distance modulus 24.47 +/- 0.07 mag, 785 +/- 25 kpc (McConnachie et al. 2005, Table 2).
  Photosphere: Teff 3388 K, R 1186 Rsun, L 166,387 Lsun (Ren et al. 2020, M31_ID_404);
    alternatives Teff 3362 K, log L 5.143 (Wang et al. 2021); Teff 3530 K, log L 5.405,
    A_V 1.1 (Gordon et al. 2016).
  Extinction laws: Cardelli, Clayton & Mathis 1989 (CCM89), Fitzpatrick 1999 (F99),
    Gordon et al. 2023 (G23, used for the SED because it reaches 32 um), all R_V = 3.1,
    as implemented in dust_extinction (Gordon 2024, JOSS 9, 7023).

Outputs
  figures/j0046_dust_temperature.png, figures/j0046_sed.png, figures/j0046_colours.png
  data/WISEA_J004648.83+420418.2/j0046_physics_results.json
  data/WISEA_J004648.83+420418.2/j0046_wise_temperature.csv, j0046_ztf_binned.csv
"""
from pathlib import Path
import json, io
import numpy as np, pandas as pd, requests
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.optimize import brentq, least_squares
from astropy.time import Time
import astropy.units as u, astropy.constants as const
from dust_extinction.parameter_averages import CCM89, F99, G23

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data/WISEA_J004648.83+420418.2"
FILT = ROOT / "data/filters"; FILT.mkdir(exist_ok=True)
FIG = ROOT / "figures"
CNTR = 121142401351014519
GAIA_ID = 375318156704165760
RA, DEC = 11.7034584, 42.0717362
rng = np.random.default_rng(20261206)
NMC = 4000

h, c, k = const.h.cgs.value, const.c.cgs.value, const.k_B.cgs.value
sigma_sb = const.sigma_sb.cgs.value
RSUN, LSUN, AU = const.R_sun.cgs.value, const.L_sun.cgs.value, const.au.cgs.value
JY = 1e-23

DM, DM_ERR = 24.47, 0.07                       # McConnachie et al. 2005
D_CM = 10 ** ((DM + 5) / 5) * const.pc.cgs.value
D_FRAC_ERR = np.log(10) / 5 * DM_ERR             # fractional distance error

# WISE (Explanatory Supplement 4.4h Table 1; Jarrett et al. 2011)
WISE = {"W1": dict(lam=3.3526, F0=309.540, F0s=306.682),
        "W2": dict(lam=4.6028, F0=171.787, F0s=170.663),
        "W3": dict(lam=11.5608, F0=31.674, F0s=29.045),
        "W4": dict(lam=22.0883, F0=8.363, F0s=8.284)}
# Explanatory Supplement 4.4h Table 2: f_c for B_nu(T); T = inf row is the nu^2 (Rayleigh-Jeans) row.
FC_T = np.array([100, 141, 200, 283, 400, 566, 800, 1130, np.inf])
FC = {"W1": np.array([17.2062, 4.0882, 2.0577, 1.3917, 1.1316, 1.0263, 0.9884, 0.9801, 1.0084]),
      "W2": np.array([3.9096, 1.9739, 1.3448, 1.1124, 1.0229, 0.9919, 0.9853, 0.9877, 1.0066]),
      "W3": np.array([2.6588, 1.4002, 1.0006, 0.8791, 0.8622, 0.8833, 0.9125, 0.9406, 1.0088]),
      "W4": np.array([1.0032, 0.9852, 0.9833, 0.9865, 0.9903, 0.9935, 0.9958, 0.9975, 1.0013])}

PHOT = {"Ren2020": dict(T=3388.0, R=1186.0, L=166387.0),
        "Wang2021": dict(T=3362.0, L=10 ** 5.143),
        "Gordon2016": dict(T=3530.0, L=10 ** 5.405)}
for p in PHOT.values():
    p.setdefault("R", np.sqrt(p["L"] * LSUN / (4 * np.pi * sigma_sb * p["T"] ** 4)) / RSUN)


def bnu(lam_um, T):
    nu = c / (np.asarray(lam_um) * 1e-4)
    x = h * nu / (k * T)
    return 2 * h * nu ** 3 / c ** 2 / np.expm1(x)


def bb_fnu_jy(lam_um, T, R_cm):
    """Model: blackbody of radius R at the M31 distance, flux density in Jy."""
    return np.pi * bnu(lam_um, T) * (R_cm / D_CM) ** 2 / JY


def fc_interp(band, T):
    x = 1.0 / np.asarray(FC_T)  # interpolate in 1/T; 1/inf = 0
    o = np.argsort(x)
    return np.interp(1.0 / T, x[o], FC[band][o])


# ---------------------------------------------------------------- filters (SVO FPS)
def svo_curve(fid):
    f = FILT / (fid.replace("/", "_") + ".dat")
    if not f.exists():
        r = requests.get("https://svo2.cab.inta-csic.es/theory/fps/getdata.php",
                         params=dict(format="ascii", id=fid), timeout=60)
        r.raise_for_status(); f.write_text(r.text)
    a = np.loadtxt(f)
    return a[:, 0] / 1e4, a[:, 1]          # um, transmission


def svo_param(fid, name):
    f = FILT / (fid.replace("/", "_") + ".xml")
    if not f.exists():
        r = requests.get("https://svo2.cab.inta-csic.es/theory/fps/fps.php", params=dict(ID=fid), timeout=60)
        r.raise_for_status(); f.write_text(r.text)
    import re
    m = re.search(rf'name="{name}"[^>]*value="([^"]*)"', f.read_text())
    return float(m.group(1))


def band_mean_fnu(fid, fnu_func):
    """Photon-weighted band mean Fnu = int Fnu T dlam/lam / int T dlam/lam (model only)."""
    lam, T = svo_curve(fid)
    w = T / lam
    return np.trapezoid(fnu_func(lam) * w, lam) / np.trapezoid(w, lam)


def band_extinction(fid, ext_mag_func, src_fnu):
    """A_band for a source spectrum src_fnu(lam) (photon-counting detector)."""
    lam, T = svo_curve(fid)
    s = src_fnu(lam) * T / lam
    return -2.5 * np.log10(np.trapezoid(s * 10 ** (-0.4 * ext_mag_func(lam)), lam) / np.trapezoid(s, lam))


res = {}

# ======================================================== 1. WISE colour temperature
v = pd.read_parquet(ROOT / "data/m31/visits_corrected.parquet")
v = v[v.cntr == CNTR]
w = v.pivot_table(index="ep", columns="band", values=["mjd", "mag", "err"])
w = pd.DataFrame({"mjd": w["mjd"]["W1"], "m1": w["mag"]["W1"], "e1": w["err"]["W1"],
                  "m2": w["mag"]["W2"], "e2": w["err"]["W2"]}).dropna().reset_index()
RJ = (WISE["W2"]["lam"] / WISE["W1"]["lam"]) ** 2   # ratio limit as T -> inf


def solve_T(ratio, lam1=WISE["W1"]["lam"], lam2=WISE["W2"]["lam"]):
    if not np.isfinite(ratio) or ratio <= 0 or ratio >= (lam2 / lam1) ** 2:
        return np.nan
    f = lambda T: bnu(lam1, T) / bnu(lam2, T) - ratio
    lo, hi = 60.0, 1e7
    if f(lo) * f(hi) > 0:
        return np.nan
    return brentq(f, lo, hi)


def fluxes(m1, m2, colour_corr_T=None):
    if colour_corr_T is None:
        return WISE["W1"]["F0"] * 10 ** (-0.4 * m1), WISE["W2"]["F0"] * 10 ** (-0.4 * m2)
    return (WISE["W1"]["F0s"] * 10 ** (-0.4 * m1) / fc_interp("W1", colour_corr_T),
            WISE["W2"]["F0s"] * 10 ** (-0.4 * m2) / fc_interp("W2", colour_corr_T))


def T_and_R(m1, m2, phot=None, cc=False):
    F1, F2 = fluxes(m1, m2)
    if phot is not None:
        F1, F2 = F1 - phot[0], F2 - phot[1]
    T = solve_T(F1 / F2)
    if cc and np.isfinite(T):                         # iterate the colour correction
        for _ in range(6):
            F1, F2 = fluxes(m1, m2, T)
            if phot is not None:
                F1, F2 = F1 - phot[0], F2 - phot[1]
            T = solve_T(F1 / F2)
            if not np.isfinite(T):
                break
    if not np.isfinite(T):
        return np.nan, np.nan
    R = D_CM * np.sqrt(F2 * JY / (np.pi * bnu(WISE["W2"]["lam"], T)))
    return T, R


# photosphere models at W1, W2 (blackbody, no extinction; A_V = 1.1 gives < 0.1 mag here)
phot_w = {}
for name, p in PHOT.items():
    R = p["R"] * RSUN
    phot_w[name] = (bb_fnu_jy(WISE["W1"]["lam"], p["T"], R), bb_fnu_jy(WISE["W2"]["lam"], p["T"], R))
ext_g23 = G23(Rv=3.1)
A_w = {b: 1.1 * float(ext_g23(WISE[b]["lam"] * u.um)) for b in ("W1", "W2")}

rows = []
for _, r in w.iterrows():
    out = dict(ep=int(r.ep), mjd=r.mjd, year=Time(r.mjd, format="mjd").decimalyear,
               W1=r.m1, W2=r.m2, e1=r.e1, e2=r.e2)
    F1, F2 = fluxes(r.m1, r.m2)
    out.update(F1_mJy=F1 * 1e3, F2_mJy=F2 * 1e3, W1mW2=r.m1 - r.m2)
    for name, phot in phot_w.items():
        out[f"phot_frac_W1_{name}"] = phot[0] / F1
        out[f"phot_frac_W2_{name}"] = phot[1] / F2
    m1s = r.m1 + rng.normal(0, r.e1, NMC); m2s = r.m2 + rng.normal(0, r.e2, NMC)
    for lab, kw in [("raw", {}), ("raw_cc", dict(cc=True)), ("sub", dict(phot=phot_w["Ren2020"]))]:
        T0, R0 = T_and_R(r.m1, r.m2, **kw)
        TR = np.array([T_and_R(a, b, **kw) for a, b in zip(m1s, m2s)])
        good = np.isfinite(TR[:, 0])
        q = lambda x: np.nanpercentile(x, [16, 50, 84])
        Tq, Rq = q(TR[good, 0]), q(TR[good, 1] / AU)
        out.update({f"T_{lab}": T0, f"T_{lab}_lo": Tq[0], f"T_{lab}_hi": Tq[2],
                    f"R_{lab}_au": R0 / AU, f"R_{lab}_lo": Rq[0], f"R_{lab}_hi": Rq[2],
                    f"fgood_{lab}": good.mean()})
        Lbb = 4 * np.pi * R0 ** 2 * sigma_sb * T0 ** 4 / LSUN
        out[f"L_{lab}_Lsun"] = Lbb
    rows.append(out)
wt = pd.DataFrame(rows)
wt.to_csv(SRC / "j0046_wise_temperature.csv", index=False)


def window(df, y0, y1):
    return df[(df.year >= y0) & (df.year < y1)]


summ = {}
for lab in ("raw", "raw_cc", "sub"):
    for y0, y1, tag in [(2014, 2015, "2014"), (2019.5, 2020.6, "2019.5-2020.6"), (2023, 2025, "2023-2024")]:
        s = window(wt, y0, y1)
        Tsig = (s[f"T_{lab}_hi"] - s[f"T_{lab}_lo"]) / 2
        Rsig = (s[f"R_{lab}_hi"] - s[f"R_{lab}_lo"]) / 2
        ok = np.isfinite(s[f"T_{lab}"])
        if ok.sum() == 0:
            continue
        wT = 1 / Tsig[ok] ** 2; wR = 1 / Rsig[ok] ** 2
        summ[f"{lab}_{tag}"] = dict(
            T=float(np.sum(wT * s[f"T_{lab}"][ok]) / wT.sum()), T_err=float(wT.sum() ** -0.5),
            R_au=float(np.sum(wR * s[f"R_{lab}_au"][ok]) / wR.sum()), R_err=float(wR.sum() ** -0.5),
            L_Lsun=float(s[f"L_{lab}_Lsun"][ok].median()), n=int(ok.sum()))
    # linear trends 2014-2020.6 and 2020.6-2024.6 (weighted least squares, 1 sigma from covariance)
    for y0, y1, tag in [(2014, 2020.6, "trend_2014_2020"), (2020.6, 2025, "trend_2020_2024"), (2014, 2025, "trend_2014_2024")]:
        s = window(wt, y0, y1); s = s[np.isfinite(s[f"T_{lab}"])]
        for col, scol in [(f"T_{lab}", "T"), (f"R_{lab}_au", "R")]:
            lo = s[f"{scol}_{lab}_lo"]; hi = s[f"{scol}_{lab}_hi"]
            sig = (hi - lo) / 2
            A = np.vstack([np.ones(len(s)), s.year - 2019]).T
            W = np.diag(1 / sig ** 2)
            cov = np.linalg.inv(A.T @ W @ A); beta = cov @ A.T @ W @ s[col].values
            chi2 = float(np.sum((s[col].values - A @ beta) ** 2 / sig ** 2)); dof = len(s) - 2
            scale = max(1.0, np.sqrt(chi2 / dof)) if dof > 0 else 1.0
            summ[f"{lab}_{tag}_{scol}"] = dict(slope_per_yr=float(beta[1]), slope_err=float(np.sqrt(cov[1, 1]) * scale),
                                              chi2_dof=chi2 / max(dof, 1), n=len(s))
res["wise"] = dict(summary=summ,
                   phot_models={k2: dict(T=p["T"], R_Rsun=p["R"], W1_mJy=phot_w[k2][0] * 1e3, W2_mJy=phot_w[k2][1] * 1e3)
                                for k2, p in PHOT.items()},
                   A_W1_W2_for_AV1p1_G23=A_w,
                   phot_frac_ranges={c2: [float(wt[c2].min()), float(wt[c2].max())] for c2 in wt.columns if c2.startswith("phot_frac")},
                   distance_kpc=D_CM / const.kpc.cgs.value, R_frac_sys_err_distance=D_FRAC_ERR,
                   n_visit_pairs=len(wt))

# AllWISE 2010 epochs (not drift corrected; different pipeline) for reference
wb = pd.read_csv(SRC / "wise_binned.csv")
aw = wb[wb.survey == "AllWISE"].pivot_table(index="date", columns="band", values=["mag", "err", "mjd"])
aw_rows = []
for d0, r in aw.iterrows():
    T0, R0 = T_and_R(r["mag"]["W1"], r["mag"]["W2"])
    TR = np.array([T_and_R(a, b) for a, b in zip(r["mag"]["W1"] + rng.normal(0, r["err"]["W1"], NMC),
                                                 r["mag"]["W2"] + rng.normal(0, r["err"]["W2"], NMC))])
    aw_rows.append(dict(date=d0, year=Time(r["mjd"]["W1"], format="mjd").decimalyear, W1=r["mag"]["W1"], W2=r["mag"]["W2"],
                        T=T0, T_lo=np.nanpercentile(TR[:, 0], 16), T_hi=np.nanpercentile(TR[:, 0], 84),
                        R_au=R0 / AU, R_lo=np.nanpercentile(TR[:, 1], 16) / AU, R_hi=np.nanpercentile(TR[:, 1], 84) / AU))
aw_t = pd.DataFrame(aw_rows)
res["wise"]["allwise_2010"] = aw_t.to_dict("records")

# figure 1
C1, C2, C3 = "#257de0", "#f47230", "#666666"
fig, ax = plt.subplots(3, 1, figsize=(7, 8.5), sharex=True, constrained_layout=True)
yr = wt.year
ax[0].errorbar(yr, wt.W1mW2, yerr=np.hypot(wt.e1, wt.e2), fmt="o", ms=5, color=C3, capsize=0, lw=1)
ax[0].set_ylabel("W1 $-$ W2 (Vega mag)")
for lab, col, mk, name in [("raw", C1, "o", "W1/W2 colour temperature (no photosphere removed)"),
                           ("sub", C2, "s", "after subtracting model photosphere (Ren+2020 blackbody)")]:
    ok = np.isfinite(wt[f"T_{lab}"])
    ax[1].errorbar(yr[ok], wt[f"T_{lab}"][ok], yerr=[wt[f"T_{lab}"][ok] - wt[f"T_{lab}_lo"][ok], wt[f"T_{lab}_hi"][ok] - wt[f"T_{lab}"][ok]],
                   fmt=mk, ms=5, color=col, lw=1, label=name)
    ax[2].errorbar(yr[ok], wt[f"R_{lab}_au"][ok], yerr=[wt[f"R_{lab}_au"][ok] - wt[f"R_{lab}_lo"][ok], wt[f"R_{lab}_hi"][ok] - wt[f"R_{lab}_au"][ok]],
                   fmt=mk, ms=5, color=col, lw=1, label=name)
ax[1].errorbar(aw_t.year, aw_t["T"], yerr=[aw_t["T"] - aw_t.T_lo, aw_t.T_hi - aw_t["T"]], fmt="o", mfc="white", color=C1, lw=1,
               label="AllWISE and post-cryo 2010-2011 (not drift corrected)")
ax[2].errorbar(aw_t.year, aw_t.R_au, yerr=[aw_t.R_au - aw_t.R_lo, aw_t.R_hi - aw_t.R_au], fmt="o", mfc="white", color=C1, lw=1)
ax[2].axhline(PHOT["Ren2020"]["R"] * RSUN / AU, color=C3, ls=":", lw=1)
ax[2].text(2011.5, PHOT["Ren2020"]["R"] * RSUN / AU * 1.04, "stellar radius, Ren et al. 2020", color=C3, fontsize=8)
ax[1].set_ylabel("blackbody T (K)"); ax[2].set_ylabel("blackbody radius (au)\nat 783 kpc (DM 24.47)")
ax[1].set_yscale("log"); ax[2].set_yscale("log")
from matplotlib.ticker import ScalarFormatter, FixedLocator, NullFormatter
ax[1].yaxis.set_major_locator(FixedLocator([1500, 2000, 3000, 4000, 6000, 10000]))
ax[2].yaxis.set_major_locator(FixedLocator([2, 3, 5, 7, 10, 15, 20]))
for a_ in ax[1:]:
    a_.yaxis.set_major_formatter(ScalarFormatter()); a_.yaxis.set_minor_formatter(NullFormatter())
ax[1].legend(fontsize=7, loc="upper right", frameon=False)
ax[2].set_xlabel("year")
for a in ax:
    a.grid(alpha=0.25, lw=0.5)
ax[0].set_title("WISEA J004648.83+420418.2: single-blackbody (model) fits to NEOWISE W1/W2", fontsize=9)
fig.savefig(FIG / "j0046_dust_temperature.png", dpi=200); plt.close(fig)

# ======================================================== 2. SED
a = pd.read_parquet(ROOT / "data/m31/allwise_psd.parquet")
aw_row = a[a.cntr == CNTR].iloc[0]
gcache = SRC / "gaia_dr3.csv"; tcache = SRC / "twomass_psc.csv"
if not gcache.exists() or not tcache.exists():
    import pyvo
    s = pyvo.dal.TAPService("https://irsa.ipac.caltech.edu/TAP")
    s.search("select source_id,ra,dec,phot_g_mean_mag,phot_bp_mean_mag,phot_rp_mean_mag,phot_g_mean_flux_over_error,"
             "phot_bp_mean_flux_over_error,phot_rp_mean_flux_over_error,phot_bp_rp_excess_factor,phot_variable_flag,ruwe "
             f"from gaia_dr3_source where source_id={GAIA_ID}").to_table().to_pandas().to_csv(gcache, index=False)
    s.search("select designation,ra,dec,j_m,j_msigcom,h_m,h_msigcom,k_m,k_msigcom,ph_qual,cc_flg,jdate from fp_psc "
             f"where contains(point('ICRS',ra,dec),circle('ICRS',{RA},{DEC},0.0006))=1").to_table().to_pandas().to_csv(tcache, index=False)
gd = pd.read_csv(gcache).iloc[0]; tm = pd.read_csv(tcache).iloc[0]
sed = []
for b, fid, col, snr in [("G", "GAIA/GAIA3.G", "phot_g_mean_mag", "phot_g_mean_flux_over_error"),
                         ("BP", "GAIA/GAIA3.Gbp", "phot_bp_mean_mag", "phot_bp_mean_flux_over_error"),
                         ("RP", "GAIA/GAIA3.Grp", "phot_rp_mean_mag", "phot_rp_mean_flux_over_error")]:
    sed.append(dict(band=b, fid=fid, lam=svo_param(fid, "WavelengthPivot") / 1e4, F0=svo_param(fid, "ZeroPoint"),
                    mag=gd[col], err=1.0857 / gd[snr], epoch="2014.6-2017.4 (Gaia DR3 mean)"))
jd_year = Time(tm.jdate, format="jd").decimalyear
for b, fid, col in [("J", "2MASS/2MASS.J", "j"), ("H", "2MASS/2MASS.H", "h"), ("Ks", "2MASS/2MASS.Ks", "k")]:
    sed.append(dict(band=b, fid=fid, lam=svo_param(fid, "WavelengthEff") / 1e4, F0=svo_param(fid, "ZeroPoint"),
                    mag=tm[f"{col}_m"], err=tm[f"{col}_msigcom"], epoch=f"{jd_year:.2f} (2MASS PSC)"))
for b in ("W1", "W2", "W3", "W4"):
    n = b.lower()
    sed.append(dict(band=b, fid=f"WISE/WISE.{b}", lam=WISE[b]["lam"], F0=WISE[b]["F0"], mag=aw_row[f"{n}mpro"],
                    err=aw_row[f"{n}sigmpro"], epoch="2010.0-2010.6 (AllWISE)"))
sed = pd.DataFrame(sed)
sed["Fnu_mJy"] = sed.F0 * 10 ** (-0.4 * sed.mag) * 1e3
sed["Fnu_err"] = sed.Fnu_mJy * 0.4 * np.log(10) * sed.err

AV = 1.1  # Gordon et al. 2016
pR = PHOT["Ren2020"]
ext_sed = lambda lam: AV * ext_g23(np.clip(lam, 1 / 10.9, 32) * u.um)
phot_model = lambda lam: bb_fnu_jy(lam, pR["T"], pR["R"] * RSUN) * 10 ** (-0.4 * ext_sed(lam))
mod = []
for _, r in sed.iterrows():
    if r.band.startswith("W"):
        fc = fc_interp(r.band, pR["T"])  # ~1 for a 3388 K photosphere (Rayleigh-Jeans side)
        m = phot_model(np.array([r.lam]))[0]
    else:
        m = band_mean_fnu(r.fid, phot_model)
    mod.append(m * 1e3)
sed["phot_model_mJy"] = mod
sed["excess_mJy"] = sed.Fnu_mJy - sed.phot_model_mJy
sed["obs_over_model"] = sed.Fnu_mJy / sed.phot_model_mJy
sed["excess_mag"] = -2.5 * np.log10(sed.obs_over_model)

# alternative photospheres for the W3/W4 excess range
alt = {}
for name, p in PHOT.items():
    for b in ("W3", "W4"):
        m = bb_fnu_jy(WISE[b]["lam"], p["T"], p["R"] * RSUN) * 10 ** (-0.4 * float(AV * ext_g23(WISE[b]["lam"] * u.um)))
        alt[f"{name}_{b}_obs_over_model"] = float(sed.loc[sed.band == b, "Fnu_mJy"].iloc[0] / (m * 1e3))

# warm-dust blackbody (model) fitted to the excess in bands with > 3 sigma excess (W-bands only)
fitb = sed[sed.band.str.startswith("W") & (sed.excess_mJy > 3 * sed.Fnu_err)]
def resid(p):
    T, logR = p
    return (fitb.excess_mJy - bb_fnu_jy(fitb.lam.values, T, 10 ** logR) * 1e3) / fitb.Fnu_err
fit4 = None
if len(fitb) >= 3:   # 4-band fit kept only as a test: a large chi2 means the blackbody photosphere misfits W1/W2
    sol = least_squares(resid, [600, np.log10(50 * AU)], bounds=([100, 13], [3000, 18]))
    chi2 = float(np.sum(sol.fun ** 2)); dof = len(fitb) - 2
    fit4 = dict(bands=list(fitb.band), T=float(sol.x[0]), chi2=chi2, dof=dof)

# Adopted warm-dust model: blackbody through the W3 and W4 excess only (two bands, two parameters,
# exact solution, no goodness of fit). W3/W4 colour corrections for the dust temperature applied
# iteratively (Explanatory Supplement Table 2). Errors from Monte Carlo over the AllWISE errors.
m3, e3 = aw_row.w3mpro, aw_row.w3sigmpro; m4, e4 = aw_row.w4mpro, aw_row.w4sigmpro
p3 = float(sed.loc[sed.band == "W3", "phot_model_mJy"].iloc[0]) / 1e3
p4 = float(sed.loc[sed.band == "W4", "phot_model_mJy"].iloc[0]) / 1e3
def dust34(m3_, m4_, cc=True):
    F3 = WISE["W3"]["F0"] * 10 ** (-0.4 * m3_) - p3; F4 = WISE["W4"]["F0"] * 10 ** (-0.4 * m4_) - p4
    T = solve_T(F3 / F4, WISE["W3"]["lam"], WISE["W4"]["lam"])
    for _ in range(8 if cc else 0):
        if not np.isfinite(T):
            break
        F3 = WISE["W3"]["F0s"] * 10 ** (-0.4 * m3_) / fc_interp("W3", T) - p3
        F4 = WISE["W4"]["F0s"] * 10 ** (-0.4 * m4_) / fc_interp("W4", T) - p4
        T = solve_T(F3 / F4, WISE["W3"]["lam"], WISE["W4"]["lam"])
    if not np.isfinite(T):
        return np.nan, np.nan, np.nan
    R = D_CM * np.sqrt(F4 * JY / (np.pi * bnu(WISE["W4"]["lam"], T)))
    return T, R, 4 * np.pi * R ** 2 * sigma_sb * T ** 4 / LSUN
T34, R34, L34 = dust34(m3, m4)
T34n, R34n, _ = dust34(m3, m4, cc=False)
mc = np.array([dust34(a_, b_) for a_, b_ in zip(m3 + rng.normal(0, e3, NMC), m4 + rng.normal(0, e4, NMC))])
okm = np.isfinite(mc[:, 0])
pc = lambda x: [float(y) for y in np.percentile(x[okm], [16, 50, 84])]
dust_fit = dict(bands=["W3", "W4"], T=float(T34), T_p16_50_84=pc(mc[:, 0]), T_no_colour_corr=float(T34n),
                R_au=float(R34 / AU), R_p16_50_84_au=pc(mc[:, 1] / AU), L_Lsun=float(L34), L_p16_50_84=pc(mc[:, 2]),
                frac_mc_valid=float(okm.mean()), fc_W3=float(fc_interp("W3", T34)), fc_W4=float(fc_interp("W4", T34)),
                W4_red_source_note="F_nu(W4)/F_nu(W3) slope alpha < 1, so the 8-10% W4 red-source correction (Eq. 3) is not applied")
alpha34 = float(np.log(sed.loc[sed.band == "W4", "Fnu_mJy"].iloc[0] / sed.loc[sed.band == "W3", "Fnu_mJy"].iloc[0])
                / np.log(WISE["W4"]["lam"] / WISE["W3"]["lam"]))
dust_fit["alpha_W3W4_Fnu_nu^-alpha"] = alpha34
dust_fit["fit4_test"] = fit4
res["sed"] = dict(table=sed.drop(columns=["fid"]).to_dict("records"), A_V=AV, photosphere="Ren2020 blackbody, G23 R_V=3.1",
                  alt_photospheres=alt, dust_fit=dust_fit, gaia=dict(bp_rp_excess=float(gd.phot_bp_rp_excess_factor), ruwe=float(gd.ruwe)))

fig, ax = plt.subplots(figsize=(7, 4.6), constrained_layout=True)
lam = np.logspace(np.log10(0.35), np.log10(30), 400)
nuFnu = lambda l, f_mJy: f_mJy * 1e-26 * c / (l * 1e-4)  # erg s^-1 cm^-2
ax.plot(lam, nuFnu(lam, phot_model(lam) * 1e3), color=C3, lw=1.5,
        label=f"model photosphere: blackbody {pR['T']:.0f} K, {pR['R']:.0f} Rsun (Ren+2020), A_V=1.1 (G23)")
if dust_fit:
    dmod = bb_fnu_jy(lam, dust_fit["T"], dust_fit["R_au"] * AU) * 1e3
    ax.plot(lam, nuFnu(lam, dmod), color=C2, lw=1.5, ls="--", label=f"model warm dust: blackbody {dust_fit['T']:.0f} K through the W3, W4 excess (2 bands, 2 parameters)")
    ax.plot(lam, nuFnu(lam, dmod + phot_model(lam) * 1e3), color=C1, lw=1, ls=":", label="sum of the two models")
for grp, mk, lab in [(("G", "BP", "RP"), "D", "Gaia DR3 (2014-2017 mean)"), (("J", "H", "Ks"), "s", f"2MASS ({jd_year:.1f})"),
                     (("W1", "W2", "W3", "W4"), "o", "AllWISE (2010)")]:
    s = sed[sed.band.isin(grp)]
    ax.errorbar(s.lam, nuFnu(s.lam, s.Fnu_mJy), yerr=nuFnu(s.lam, s.Fnu_err), fmt=mk, ms=7, color=C1, mfc="white" if mk == "D" else C1, lw=1, label=lab)
for _, r in sed.iterrows():
    ax.annotate(r.band, (r.lam, nuFnu(r.lam, r.Fnu_mJy)), textcoords="offset points", xytext=(4, 6), fontsize=7, color="#191919")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("wavelength (um)"); ax.set_ylabel(r"$\nu F_\nu$ (erg s$^{-1}$ cm$^{-2}$)")
ax.set_ylim(nuFnu(lam, phot_model(lam) * 1e3).max() * 3e-3, nuFnu(lam, phot_model(lam) * 1e3).max() * 4)
ax.legend(fontsize=6.5, frameon=False, loc="lower left")
ax.grid(alpha=0.25, lw=0.5)
ax.set_title("WISEA J004648.83+420418.2: archival SED (epochs differ)", fontsize=9)
fig.savefig(FIG / "j0046_sed.png", dpi=200); plt.close(fig)

# ======================================================== 3. ZTF colours
BIN = 30.0
z = []
for b in "gri":
    d = pd.read_csv(SRC / f"ztf_{b}_raw.csv"); d = d[d.catflags == 0]; d["band"] = b; z.append(d)
z = pd.concat(z)
MJD0 = np.floor(z.mjd.min())
z["bin"] = np.floor((z.mjd - MJD0) / BIN).astype(int)
def agg(s):
    n = len(s)
    e = 1.253 * s.mag.std(ddof=1) / np.sqrt(n) if n >= 3 else np.sqrt(np.sum(s.magerr ** 2)) / n
    e = max(e, np.sqrt(np.sum(s.magerr ** 2)) / n)
    return pd.Series(dict(mjd=s.mjd.median(), mag=s.mag.median(), err=e, n=n, limitmag=s.limitmag.median()))
zb = z.groupby(["band", "bin"]).apply(agg, include_groups=False).reset_index()
zb["year"] = Time(zb.mjd.values, format="mjd").decimalyear
zw = zb.pivot(index="bin", columns="band", values=["mag", "err", "mjd", "n"])
col = pd.DataFrame({"mjd": zw["mjd"].mean(axis=1)})
for b in "gri":
    col[b] = zw["mag"][b]; col[f"e{b}"] = zw["err"][b]
col["year"] = Time(col.mjd.values, format="mjd").decimalyear
col["gr"] = col.g - col.r; col["egr"] = np.hypot(col.eg, col.er)
col["ri"] = col.r - col.i; col["eri"] = np.hypot(col.er, col.ei)
col.to_csv(SRC / "j0046_ztf_binned.csv")

def season(year_dec):
    """M31 season label: Jun-Feb seasons labelled by the June year."""
    return np.floor(year_dec - 0.4).astype(int)
col["season"] = season(col.year)
BASE = (2018, 2021); MINS = 2023; REC = 2025
base = col[(col.season >= BASE[0]) & (col.season <= BASE[1])]
mins = col[col.season == MINS]
rec = col[col.season == REC]
NB = 5000

def boot_delta(b, w0, w1, paired=None):
    x0 = w0[b].dropna().values; x1 = w1[b].dropna().values
    if len(x0) < 2 or len(x1) < 1:
        return None
    d0 = np.median(x1) - np.median(x0)
    bs = np.array([np.median(rng.choice(x1, len(x1))) - np.median(rng.choice(x0, len(x0))) for _ in range(NB)])
    return dict(delta=float(d0), err=float(bs.std()), n0=len(x0), n1=len(x1),
                base_median=float(np.median(x0)), win_median=float(np.median(x1)), boot=bs)

dip = {b: boot_delta(b, base, mins) for b in "gri"}
# paired windows: only bins where both bands were measured
def paired_delta(b1, b2, w0, w1):
    p0 = w0.dropna(subset=[b1, b2]); p1 = w1.dropna(subset=[b1, b2])
    if len(p0) < 2 or len(p1) < 1:
        return None
    out = {}
    bs = []
    for _ in range(NB):
        i0 = rng.integers(0, len(p0), len(p0)); i1 = rng.integers(0, len(p1), len(p1))
        d1 = np.median(p1[b1].values[i1]) - np.median(p0[b1].values[i0])
        d2 = np.median(p1[b2].values[i1]) - np.median(p0[b2].values[i0])
        bs.append((d1, d2, d1 / d2))
    bs = np.array(bs)
    d1 = np.median(p1[b1]) - np.median(p0[b1]); d2 = np.median(p1[b2]) - np.median(p0[b2])
    return dict(**{f"d{b1}": float(d1), f"d{b2}": float(d2), "ratio": float(d1 / d2),
                   "ratio_p16_50_84": [float(x) for x in np.percentile(bs[:, 2], [16, 50, 84])],
                   f"d{b1}_err": float(bs[:, 0].std()), f"d{b2}_err": float(bs[:, 1].std()), "n0": len(p0), "n1": len(p1)})
pair_ri = paired_delta("r", "i", base, mins)
pair_gr = paired_delta("g", "r", base, mins)

# slope of i vs r and g vs r over all paired bins (ODR-like: bisector of OLS(y|x) and OLS(x|y))
def bisector_slope(x, y):
    b1 = np.polyfit(x, y, 1)[0]; b2 = 1 / np.polyfit(y, x, 1)[0]
    return (b1 * b2 - 1 + np.sqrt((1 + b1 ** 2) * (1 + b2 ** 2))) / (b1 + b2)
slopes = {}
for b in ("i", "g"):
    p = col[(col.season <= 2024)].dropna(subset=["r", b])
    s0 = bisector_slope(p.r.values, p[b].values)
    bs = [bisector_slope(*p[["r", b]].values[rng.integers(0, len(p), len(p))].T) for _ in range(2000)]
    slopes[f"d{b}/dr"] = dict(slope=float(s0), err=float(np.std(bs)), n=len(p))

# Model ratios. Monochromatic at SVO effective wavelength, and band-integrated over a 3388 K blackbody (model)
ztf_fid = {b: f"Palomar/ZTF.{b}" for b in "gri"}
lam_eff = {b: svo_param(ztf_fid[b], "WavelengthEff") / 1e4 for b in "gri"}
src = lambda lam: bnu(lam, PHOT["Ren2020"]["T"])
laws = {}
for name, law in [("CCM89", CCM89(Rv=3.1)), ("F99", F99(Rv=3.1))]:
    mono = {b: float(law(lam_eff[b] * u.um)) for b in "gri"}
    integ = {b: band_extinction(ztf_fid[b], lambda l: 1.0 * law(np.clip(l, 1 / 9.99, 1 / 0.301) * u.um), src) for b in "gri"}
    laws[name] = dict(A_over_AV_mono=mono, A_over_AV_band_3388K=integ,
                      Ar_Ai_mono=mono["r"] / mono["i"], Ag_Ar_mono=mono["g"] / mono["r"],
                      Ar_Ai_band=integ["r"] / integ["i"], Ag_Ar_band=integ["g"] / integ["r"])
# extinction ratios integrated over the dipped-state spectrum are near-identical; grey extinction gives 1.0.
# Temperature change (blackbody model): fixed radius and fixed luminosity; T' chosen to give the observed dr
def bb_dm(b, T1, mode):
    T0 = PHOT["Ren2020"]["T"]
    lam, Tr = svo_curve(ztf_fid[b]); w = Tr / lam
    f0 = np.trapezoid(bnu(lam, T0) * w, lam); f1 = np.trapezoid(bnu(lam, T1) * w, lam)
    scale = (T0 / T1) ** 4 if mode == "fixedL" else 1.0   # R^2 ~ L/T^4
    return -2.5 * np.log10(f1 / f0 * scale)
temp = {}
dr_obs = pair_ri["dr"] if pair_ri else dip["r"]["delta"]
for mode in ("fixedR", "fixedL"):
    T1 = brentq(lambda T: bb_dm("r", T, mode) - dr_obs, 1500, PHOT["Ren2020"]["T"] - 1)
    dm = {b: bb_dm(b, T1, mode) for b in "gri"}
    temp[mode] = dict(T_new=float(T1), dm=dm, dr_di=dm["r"] / dm["i"], dg_dr=dm["g"] / dm["r"])
# R_V dependence of A_r/A_i (CCM89, band-integrated over the 3388 K blackbody); R_V that reproduces the data
rv_scan = {}
for Rv in (2.0, 2.5, 3.1, 4.0, 5.0, 5.5):
    law = CCM89(Rv=Rv)
    Ab = {b: band_extinction(ztf_fid[b], lambda l: law(np.clip(l, 1 / 9.99, 1 / 0.301) * u.um), src) for b in "gri"}
    rv_scan[str(Rv)] = dict(Ar_Ai=Ab["r"] / Ab["i"], Ag_Ar=Ab["g"] / Ab["r"])
def ccm_ratio(Rv):
    law = CCM89(Rv=Rv)
    return (band_extinction(ztf_fid["r"], lambda l: law(np.clip(l, 1 / 9.99, 1 / 0.301) * u.um), src) /
            band_extinction(ztf_fid["i"], lambda l: law(np.clip(l, 1 / 9.99, 1 / 0.301) * u.um), src))
obs_ratio = pair_ri["ratio"]
rv_match = {}
for tag, val in [("central", obs_ratio), ("p16", pair_ri["ratio_p16_50_84"][0]), ("p84", pair_ri["ratio_p16_50_84"][2])]:
    try:
        rv_match[tag] = float(brentq(lambda R: ccm_ratio(R) - val, 1.0, 6.0))
    except ValueError:
        rv_match[tag] = None
# per-season colours
season_col = col.groupby("season").agg(gr=("gr", "median"), n_gr=("gr", "count"), ri=("ri", "median"), n_ri=("ri", "count"),
                                       r=("r", "median"), i=("i", "median"), g=("g", "median")).reset_index()

# ======================================================== 4. recovery colour
recov = {}
for c2 in ("gr", "ri"):
    x0 = base[c2].dropna().values; x1 = rec[c2].dropna().values
    if len(x1) == 0:
        recov[c2] = dict(n_recovery=0); continue
    bs = np.array([np.median(rng.choice(x1, len(x1))) - np.median(rng.choice(x0, len(x0))) for _ in range(NB)])
    recov[c2] = dict(base=float(np.median(x0)), base_scatter=float(x0.std()), recovery=float(np.median(x1)),
                     diff=float(np.median(x1) - np.median(x0)), diff_err=float(bs.std()), n0=len(x0), n1=len(x1))
recov["r_level"] = {k2: v2 for k2, v2 in boot_delta("r", base, rec).items() if k2 != "boot"}
recov["g_level"] = {k2: v2 for k2, v2 in boot_delta("g", base, rec).items() if k2 != "boot"}
mins_col = {c2: dict(median=float(mins[c2].dropna().median()), n=int(mins[c2].notna().sum())) for c2 in ("gr", "ri")}
# g detections near the limit in the minimum season
gmin = z[(z.band == "g") & (season(Time(z.mjd.values, format="mjd").decimalyear) == MINS)]
res["ztf"] = dict(bin_days=BIN, seasons=dict(baseline=BASE, minimum=MINS, recovery=REC),
                  dip={b: ({k2: v2 for k2, v2 in d.items() if k2 != "boot"} if d else None) for b, d in dip.items()},
                  paired_ri=pair_ri, paired_gr=pair_gr, slopes=slopes, laws=laws, lam_eff_um=lam_eff,
                  temperature_model=temp, ccm_rv_scan=rv_scan, ccm_rv_matching_ratio=rv_match,
                  season_colours=season_col.to_dict('records'), recovery=recov, minimum_colours=mins_col,
                  g_min_season=dict(n_det=int(len(gmin)), median_mag=float(gmin.mag.median()) if len(gmin) else None,
                                    median_limitmag=float(gmin.limitmag.median()) if len(gmin) else None),
                  last_i_epoch=float(Time(z[z.band == "i"].mjd.max(), format="mjd").decimalyear))

# figure 3
CG, CR, CI = "#008a17", "#ec4647", "#6a4ce2"
fig = plt.figure(figsize=(10, 7.5), constrained_layout=True)
gs = fig.add_gridspec(3, 2, width_ratios=[1.6, 1])
a0 = fig.add_subplot(gs[0, 0]); a1 = fig.add_subplot(gs[1, 0], sharex=a0); a2 = fig.add_subplot(gs[2, 0], sharex=a0)
b0 = fig.add_subplot(gs[0:2, 1]); b1 = fig.add_subplot(gs[2, 1])
for b, cc, mk in [("g", CG, "o"), ("r", CR, "s"), ("i", CI, "D")]:
    s = zb[zb.band == b]
    a0.errorbar(s.year, s.mag, yerr=s.err, fmt=mk, ms=4, color=cc, lw=0.8, label=f"ZTF {b}")
a0.invert_yaxis(); a0.set_ylabel("mag (30 d bins)"); a0.legend(fontsize=7, ncol=3, frameon=False)
for (y0, y1), lab in [((2018.4, 2022.4), "baseline"), ((2023.4, 2024.4), "minimum"), ((2025.4, 2026.4), "recovery")]:
    for a in (a0, a1, a2):
        a.axvspan(y0, y1, color="#e0e0e0", alpha=0.5, lw=0, zorder=0)
    a0.text(y0 + 0.05, 1.02, lab, fontsize=7, color="#666666", transform=a0.get_xaxis_transform())
a1.errorbar(col.year, col.gr, yerr=col.egr, fmt="o", ms=4, color=CG, lw=0.8); a1.set_ylabel("g $-$ r")
a2.errorbar(col.year, col.ri, yerr=col.eri, fmt="D", ms=4, color=CI, lw=0.8); a2.set_ylabel("r $-$ i"); a2.set_xlabel("year")
sc = b0.scatter(col.ri, col.r, c=col.year, cmap="Blues", vmin=2017, vmax=2026, s=22, edgecolor="#191919", lw=0.3)
b0.invert_yaxis(); b0.set_xlabel("r $-$ i"); b0.set_ylabel("r")
cb = fig.colorbar(sc, ax=b0, shrink=0.6); cb.set_label("year")
lw_ = laws["CCM89"]["A_over_AV_band_3388K"]
x0, y0 = np.nanmedian(base.ri), np.nanmedian(base.r)
AV_arrow = dr_obs / lw_["r"]
b0.annotate("", xy=(x0 + AV_arrow * (lw_["r"] - lw_["i"]), y0 + AV_arrow * lw_["r"]), xytext=(x0, y0),
            arrowprops=dict(arrowstyle="->", color=C2, lw=1.5))
b0.text(x0 + AV_arrow * (lw_["r"] - lw_["i"]) - 0.12, y0 + AV_arrow * lw_["r"] - 0.55, f"extinction, CCM89\nR_V=3.1, A_V={AV_arrow:.1f}\n(model)", fontsize=7, color="#191919", ha="left")
tm_ = temp["fixedR"]["dm"]
b0.annotate("", xy=(x0 + tm_["r"] - tm_["i"], y0 + tm_["r"]), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", color=C3, lw=1.5, ls="--"))
b0.text(x0 + tm_["r"] - tm_["i"] - 0.05, y0 + tm_["r"] - 0.25, f"blackbody {PHOT['Ren2020']['T']:.0f}$\\to${temp['fixedR']['T_new']:.0f} K\n(model, fixed R)", fontsize=7, color="#191919", ha="right")
sc2 = b1.scatter(col.gr, col.r, c=col.year, cmap="Blues", vmin=2017, vmax=2026, s=22, edgecolor="#191919", lw=0.3)
b1.invert_yaxis(); b1.set_xlabel("g $-$ r"); b1.set_ylabel("r")
for a in (a0, a1, a2, b0, b1):
    a.grid(alpha=0.25, lw=0.5)
fig.suptitle("WISEA J004648.83+420418.2: ZTF DR colours (catflags = 0, 30 d bins)", fontsize=10)
fig.savefig(FIG / "j0046_colours.png", dpi=200); plt.close(fig)


def clean(o):
    if isinstance(o, dict):
        return {str(k2): clean(v2) for k2, v2 in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(x) for x in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    return o
(SRC / "j0046_physics_results.json").write_text(json.dumps(clean(res), indent=1))
print(json.dumps(clean({k2: v2 for k2, v2 in res.items()}), indent=1)[:20000])
