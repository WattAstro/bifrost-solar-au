import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from astropy.io import fits
from astropy.time import Time
from scipy.ndimage import median_filter

repo = Path(__file__).resolve().parent.parent
halpha = repo.parent / "halpha-sunspot-rotation"
sys.path.insert(0, str(halpha / "pipeline"))
sys.modules.setdefault("imagecodecs", types.ModuleType("imagecodecs"))

from RotationRate import load_latlon, fit_spot, fit_all, spot_order, LAWS, law

fig_dir = repo / "results" / "figures"
fig_dir.mkdir(parents=True, exist_ok=True)
results_file = repo / "results" / "au_results.txt"


#----------------------------------------------------
#constants and adopted values
#----------------------------------------------------

ARCSEC = 206264.806
DAY = 86400.0
R_IAU_KM = 695700.0
AU_KM = 149597870.7
F_PST_MM = 400.0
F_TOL = 0.01
PIXEL_UM = 3.75
DRIZZLE = 3
ELLIPTICITY = 0.00083
HA_LIMB = 0.003
SU_DOPPLER = (2.851, -0.343, -0.474)


#----------------------------------------------------
#rotation rate from the sunspots
#----------------------------------------------------

table, t0 = load_latlon()
counts = table.groupby("spot_id")["day"].nunique()
tracked = spot_order(counts[counts >= 2].index)
table = table[table["spot_id"].isin(tracked)]
spots = [fit_spot(table[table["spot_id"] == sid]) for sid in tracked]
comb = fit_all(table, tracked, {f["spot_id"]: f["lat"] for f in spots})

b = np.radians(comb["lat_eff"])
w_sid = comb["omega_sid"]
w_syn = comb["omega_syn"]
w_err = comb["omega_err"]
eta_dot = w_sid - w_syn
period_sid = 360 / w_sid
period_syn = 360 / w_syn


#----------------------------------------------------
#angular size from the PST focal length
#----------------------------------------------------

limb = pd.read_csv(halpha / "results" / "angular_size.csv")
scale_native = ARCSEC * PIXEL_UM * 1e-3 / F_PST_MM
limb["R_native"] = limb["R"] / DRIZZLE
limb["alpha"] = limb["R_native"] * scale_native
limb["alpha_fit_err"] = limb["R_err"] / DRIZZLE * scale_native
limb["alpha_eph"] = limb["semi_eph"]
limb["alpha_ratio"] = limb["alpha"] / limb["alpha_eph"]
limb["t"] = Time(list(limb["t_mid"]), format="isot", scale="utc").mjd


#----------------------------------------------------
#solar radius and the AU
#----------------------------------------------------

def su_sidereal_deg_per_day(lat):
    s2 = np.sin(lat)**2
    return (SU_DOPPLER[0] + SU_DOPPLER[1] * s2 + SU_DOPPLER[2] * s2**2) * 1e-6 * DAY * 180 / np.pi

w_su_sid = su_sidereal_deg_per_day(b)
w_su_syn = w_su_sid - eta_dot
v_lit = np.radians(w_su_syn) / DAY * R_IAU_KM * np.cos(b)
R_sun = v_lit / (np.radians(w_syn) / DAY * np.cos(b))

limb["d_km"] = R_sun / np.sin(limb["alpha"] / ARCSEC)
limb["au_km"] = limb["d_km"] / limb["distance_au"]
au = limb["au_km"].mean()

w_spot_law = np.mean([law(name, np.degrees(b)) for name in LAWS])
tracer = (w_spot_law - w_su_sid) / w_su_sid
budget = {"rotation rate (spot positions + north angles)": w_err / w_syn, "PST focal length (assumed 1% tolerance)": F_TOL, "limb ellipticity": ELLIPTICITY, "limb fit (bootstrap)": limb["alpha_fit_err"].max() / limb["alpha"].mean(), "tracer: spots vs. Doppler plasma (systematic)": tracer}
total = np.sqrt(sum(v**2 for v in budget.values()))
stat = np.sqrt(budget["rotation rate (spot positions + north angles)"]**2 + budget["limb fit (bootstrap)"]**2 + budget["limb ellipticity"]**2)
sys_ = np.sqrt(budget["PST focal length (assumed 1% tolerance)"]**2 + budget["tracer: spots vs. Doppler plasma (systematic)"]**2)

v_needed = 0.1 * v_lit


#----------------------------------------------------
#component checks against manufacturer values
#----------------------------------------------------

def sellmeier_f2(lam_um):
    B = (1.34533359, 0.209073176, 0.937357162)
    C = (0.00997743871, 0.0470450767, 111.886764)
    l2 = lam_um**2
    return np.sqrt(1 + sum(Bi * l2 / (l2 - Ci) for Bi, Ci in zip(B, C)))

prism_lam = np.array([404.3, 519.3, 639.0])
prism_dev = np.array([48.0, 47.0, 45.0])
prism_n = np.sin(np.radians(60 + prism_dev) / 2) / np.sin(np.radians(30))
prism_n_err = np.cos(np.radians(60 + prism_dev) / 2) / 2 * np.radians(1.0) / np.sin(np.radians(30))
prism_f2 = sellmeier_f2(prism_lam / 1000)
abbe = (prism_n[1] - 1) / (prism_n[0] - prism_n[2])
abbe_f2 = (prism_f2[1] - 1) / (prism_f2[0] - prism_f2[2])

grating_bench = {633.0: 28, 543.0: 33}
d_bench = np.array([m * lam / (2 * np.sin(np.radians(60))) for lam, m in grating_bench.items()])

ext = fits.open(repo / "results" / "extracted_spectra_WATT.fits")
orders = ext["TRACES"].data[:, 0].astype(int)
wave = ext["WAVE"].data
white = np.nan_to_num(ext["WHITE"].data)
x_blaze = np.array([np.argmax(median_filter(row, 101)) for row in white])
m_lam = orders * wave[np.arange(len(orders)), x_blaze]
d_insitu = m_lam / (2 * np.sin(np.radians(63.5)) * np.cos(np.radians(10)))


#----------------------------------------------------
#figure: angular size against the ephemeris
#----------------------------------------------------

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.5), gridspec_kw={"width_ratios": [1, 1.25]})
dt = limb["t"] - limb["t"].iloc[0]
tt = np.linspace(dt.min() - 0.2, dt.max() + 0.2, 50)
eph = np.polyval(np.polyfit(dt, limb["alpha_eph"], 1), tt)
ax[0].plot(tt, eph, color="#555555", lw=1, label="ephemeris (comparison only)")
ax[0].errorbar(dt, limb["alpha"], yerr=limb["alpha"] * ELLIPTICITY, fmt="o", color="#0021A5", ms=4, capsize=2, label="measured, f = 400 mm")
ax[0].set_xlabel("days since 13 Oct 16:43 UTC")
ax[0].set_ylabel("angular radius $\\alpha$ (arcsec)")
ax[0].set_ylim(eph.min() - 2.5, eph.max() + 2.5)
ax[0].legend(fontsize=7, frameon=False, loc="lower right")
ax[0].set_title("(a) angular radius", fontsize=9, loc="left")
labels = ["tracer (spot vs. plasma)", "rotation rate", "PST focal length", "H$\\alpha$ limb height (one-sided)", "limb ellipticity"]
values = [budget["tracer: spots vs. Doppler plasma (systematic)"], budget["rotation rate (spot positions + north angles)"], budget["PST focal length (assumed 1% tolerance)"], HA_LIMB, budget["limb ellipticity"]]
colors = ["#FA4616", "#0021A5", "#FA4616", "#FA4616", "#0021A5"]
ax[1].barh(labels[::-1], np.array(values[::-1]) * 100, color=colors[::-1], height=0.6)
ax[1].axvline(total * 100, color="#555555", ls="--", lw=1)
ax[1].text(total * 100, 4.1, f"total {total*100:.1f}% ", fontsize=7, color="#555555", ha="right")
ax[1].set_xlabel("fractional error on the AU (%)")
ax[1].set_title("(b) AU error budget", fontsize=9, loc="left")
fig.tight_layout()
fig.savefig(fig_dir / "angular_size_au.png", dpi=300, bbox_inches="tight")


#----------------------------------------------------
#results file
#----------------------------------------------------

lines = []
lines.append(f"rotation: lat_eff {np.degrees(b):.2f} deg, w_sid {w_sid:.3f} +- {w_err:.3f} deg/d, w_syn {w_syn:.3f}, eta_dot {eta_dot:.4f}, P_sid {period_sid:.2f} +- {360/w_sid**2*w_err:.2f} d, P_syn {period_syn:.2f} +- {360/w_syn**2*w_err:.2f} d")
lines.append(f"plate scale from f: {scale_native:.5f} arcsec/native px = {scale_native/DRIZZLE:.5f} arcsec/drizzled px")
lines.append(limb[["day", "t_mid", "distance_au", "R", "R_native", "alpha", "alpha_eph", "alpha_ratio", "d_km", "au_km"]].to_string(index=False, float_format=lambda v: f"{v:.5f}"))
lines.append(f"mean alpha/alpha_eph - 1 = {(limb['alpha_ratio'].mean()-1)*100:.3f} %")
lines.append(f"SU Doppler sidereal at b: {w_su_sid:.3f} deg/d, synodic {w_su_syn:.3f}; v_lit (synodic limb, at b) {v_lit:.4f} km/s; spot-law mean {w_spot_law:.3f} deg/d")
lines.append(f"R_sun derived {R_sun:.0f} km ({(R_sun/R_IAU_KM-1)*100:+.2f}% vs IAU)")
lines.append(f"AU = {au:.4e} km = {au/AU_KM:.4f} AU; total {total*100:.2f}% -> +- {au*total:.3e} km ({au*total/AU_KM:.3f} AU); stat {stat*100:.2f}%, sys {sys_*100:.2f}%")
for k, v in budget.items():
    lines.append(f"  {k}: {v*100:.2f}%")
lines.append(f"  Ha limb height (one-sided, AU high by up to): {HA_LIMB*100:.1f}%")
lines.append(f"v precision for 10% AU: {v_needed:.3f} km/s")
lines.append(f"prism n measured {np.round(prism_n,4)} +- {np.round(prism_n_err,4)}; F2 {np.round(prism_f2,4)}; abbe meas {abbe:.1f}, F2 same lines {abbe_f2:.1f}")
lines.append(f"grating bench d (Littrow, 2 sin60) {np.round(d_bench/1000,2)} um -> {1e6/d_bench.mean():.1f} l/mm; in situ m*lam_blaze {m_lam.mean():.0f} +- {m_lam.std():.0f} nm -> d {d_insitu.mean()/1000:.3f} +- {d_insitu.std()/1000:.3f} um = {1e6/d_insitu.mean():.1f} l/mm")
results_file.write_text("\n".join(lines) + "\n")
