"""Synthetic Baryonic Tully-Fisher Relation generator.

x = log10(Vf / km s^-1), y = log10(Mb / Msun), y = s*x + b.
Scatter convention: VERTICAL (Gaussian intrinsic scatter in y).
"""
import numpy as np
import matplotlib.pyplot as plt
import sys
from pathlib import Path

#parameters
SLOPE = 3.8        #from Lelli et al. 2019
INTERCEPT = 2.0    #Vf = 100 km/s gives Mb ca 10^9.6 Msun
SIGMA_INT = 0.10   #intrinsic vertical scatter [dex]
N = 123            #number of mock galaxies
SEED = 42          #for reproducibility
X_RANGE = (1.3, 2.5)        #Vf from 20 to ca 316 km/s
ERR_X_RANGE = (0.01, 0.04)  #sigma_x [dex] (ca 2-9% on Vf)
ERR_Y_RANGE = (0.05, 0.15)  #sigma_y [dex]

#output
ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "output_prova"
OUT_DIR.mkdir(parents=True, exist_ok=True)


rng = np.random.default_rng(SEED)
#values
x_true = rng.uniform(*X_RANGE, N)
y_true = SLOPE * x_true + INTERCEPT + rng.normal(0.0, SIGMA_INT, N)

#uncertainties
err_x = rng.uniform(*ERR_X_RANGE, N)
err_y = rng.uniform(*ERR_Y_RANGE, N)
x = x_true + rng.normal(0.0, err_x)
y = y_true + rng.normal(0.0, err_y)

#create data file
np.savetxt(OUT_DIR /"assignment3_taskA_btfr.dat", np.column_stack([x, y, err_x, err_y]),
           header="x=log10(Vf/kms-1) y=log10(Mb/Msun) sigma_x sigma_y", fmt="%.5f")

#plot
fig, ax = plt.subplots(figsize=(6, 5))
ax.errorbar(x, y, xerr=err_x, yerr=err_y, fmt="o", ms=3, color="k",
            ecolor="gray", lw=0.8, label=f"mock data (N={N})")
xl = np.array([min(x.min(), X_RANGE[0]), max(x.max(), X_RANGE[1])])
ax.plot(xl, SLOPE * xl + INTERCEPT, "r-", label=f"true: y = {SLOPE} x + {INTERCEPT}")
ax.set_xlabel(r"$\log_{10}(V_f\,/\,\mathrm{km\,s^{-1}})$")
ax.set_ylabel(r"$\log_{10}(M_b\,/\,M_\odot)$")
ax.set_title("Synthetic BTFR")
ax.legend()
fig.tight_layout()
fig.savefig(OUT_DIR / "assignment3_taskA_btfr.png", dpi=170)
plt.close(fig)

#create parameters file
with open(OUT_DIR / "assignment3_taskA_parameters.txt", "w") as f:
    f.write("Task A - synthetic BTFR\n")
    f.write(f"slope = {SLOPE}\n")
    f.write(f"intercept = {INTERCEPT}\n")
    f.write(f"intrinsic scatter = {SIGMA_INT} dex\n")
    f.write("scatter convention = vertical (Gaussian in y)\n")
    f.write(f"seed = {SEED} (numpy.random.default_rng)\n")
    f.write(f"N = {N}\n")
    f.write(f"x range = {X_RANGE} (Vf ~ {10**X_RANGE[0]:.0f}-{10**X_RANGE[1]:.0f} km/s)\n")
    f.write(f"sigma_x ~ U{ERR_X_RANGE}, sigma_y ~ U{ERR_Y_RANGE} (dex)\n")
    f.write("columns of .dat: x, y, sigma_x, sigma_y\n")

print(f"y range: {y.min():.2f} - {y.max():.2f}")
print("Saved: assignment3_taskA_btfr.dat / .png, assignment3_taskA_parameters.txt")