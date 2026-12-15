"""Observational Baryonic Tully-Fisher Relation using SPARC data (Lelli et al. 2019).

x = log10(Vf / km s^-1), y = log10(Mb / Msun) (already logarithmic in table).
Propagates Vf uncertainty to log10 space without re-taking log10 of Mb.
"""
import numpy as np
import matplotlib.pyplot as plt
from astropy.io import ascii
from pathlib import Path

#in/output data
def find_repo_root(start: Path) -> Path:
  for candidate in [start, *start.parents]:
    if (candidate / "data" / "SPARC" / "BTFR_Lelli2019.mrt").exists():
      return candidate
  raise FileNotFoundError(
      "Impossibile trovare data/SPARC/BTFR_Lelli2019.mrt risalendo le cartelle"
      " da " + str(start)
  )


ROOT = find_repo_root(Path(__file__).resolve())
MRT_FILE = ROOT / "data" / "SPARC" / "BTFR_Lelli2019.mrt"
OUT_DIR = ROOT / "output_prova"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_DATA = OUT_DIR / "assignment3_taskB_btfr.dat"
OUT_PLOT = OUT_DIR / "assignment3_taskB_btfr.png"
OUT_REPORT = OUT_DIR / "assignment3_taskB.txt"

tbl = ascii.read(str(MRT_FILE))
n_total = len(tbl)

names_raw = np.array([str(n).strip() for n in tbl["Name"]])
vf = np.array(tbl["Vf"], dtype=float)            # km/s
e_vf = np.array(tbl["e_Vf"], dtype=float)        # km/s
y_raw = np.array(tbl["log(Mb)"], dtype=float)    # already log10(Mb / Msun)
e_y_raw = np.array(tbl["e_log(Mb)"], dtype=float) # dex

#cleaning data
valid = (
    np.isfinite(vf) & (vf > 0.0) &
    np.isfinite(e_vf) & (e_vf >= 0.0) &
    np.isfinite(y_raw) &
    np.isfinite(e_y_raw) & (e_y_raw >= 0.0)
)

names = names_raw[valid]
vf = vf[valid]
e_vf = e_vf[valid]
y = y_raw[valid]
sigma_y = e_y_raw[valid]

#coord, err propagation
x = np.log10(vf)
sigma_x = e_vf / (vf * np.log(10.0))

n_selected = len(x)

dtype_out = [("name", "U32"), ("x", float), ("y", float), ("sigma_x", float), ("sigma_y", float)]
data_out = np.empty(n_selected, dtype=dtype_out)
data_out["name"] = names
data_out["x"] = x
data_out["y"] = y
data_out["sigma_x"] = sigma_x
data_out["sigma_y"] = sigma_y

np.savetxt(
    OUT_DATA,
    data_out,
    fmt="%-14s %.5f %.5f %.5f %.5f",
    header="Name x=log10(Vf/kms-1) y=log10(Mb/Msun) sigma_x sigma_y",
)

#plot
fig, ax = plt.subplots(figsize=(6, 5))
ax.errorbar(
    x, y, xerr=sigma_x, yerr=sigma_y,
    fmt="o", ms=3, color="k", ecolor="gray", lw=0.8,
    label=f"SPARC BTFR (N={n_selected})",
)
##cfr with lelli slope and intercept
x_grid = np.linspace(x.min() - 0.1, x.max() + 0.1, 200)
y_pub = 3.85 * x_grid + 1.99  # Lelli et al. (2019), Table 1 (Vf, N=123)[cite: 21]
ax.plot(x_grid, y_pub, ls="--", lw=1.5, label="Lelli et al. (2019): s=3.85, I=1.99")

ax.set_xlabel(r"$\log_{10}(V_f\,/\,\mathrm{km\,s^{-1}})$")
ax.set_ylabel(r"$\log_{10}(M_b\,/\,M_\odot)$")
ax.set_title("Observational BTFR (Lelli et al. 2019)")
ax.legend()
fig.tight_layout()
fig.savefig(OUT_PLOT, dpi=170)
plt.close(fig)

#report
with open(OUT_REPORT, "w") as f:
  f.write("Task B - SPARC BTFR (Lelli et al. 2019)\n")
  f.write(f"Initial table rows = {n_total}\n")
  f.write(f"Selected sample size = {n_selected}\n")
  f.write(
      "Selection criteria = SPARC sample of 153 galaxies (from 175, i >= 30"
      " deg, Q != 3); 123 galaxies with flat Vf (<5% outer difference), finite"
      " Vf > 0, e_Vf >= 0, log(Mb), e_log(Mb) >= 0 (log10 not re-applied to"
      " Mb).\n"
  )
  f.write(
      "Mass assumptions = Mb = 1.33 * M_HI + Ups_* * L_[3.6] with Ups_* = 0.5"
      " Msun/Lsun at 3.6 um (0.11 dex galaxy-to-galaxy scatter in Mb errors;"
      " 1.33 for He; molecular gas neglected).\n"
  )
  f.write(
      "Published fit (Vf, N=123, Table 1) = ML/MCMC (emcee) with orthogonal"
      " intrinsic scatter: slope s = 3.85 +/- 0.09, intercept I = 1.99 +/-"
      " 0.18, sigma_perp = 0.026 +/- 0.007 dex, observed vertical scatter"
      " sigma_o = 0.24 dex.\n"
  )
print(f"Selected {n_selected} / {n_total} galaxies")
print(f"x range: {x.min():.3f} - {x.max():.3f}, y range: {y.min():.3f} - {y.max():.3f}")
print(f"Saved: {OUT_DATA}, {OUT_PLOT}, {OUT_REPORT}")