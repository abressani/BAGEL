"""Synthetic Baryonic Tully-Fisher Relation generator.

x = log10(Vf / km s^-1), y = log10(Mb / Msun), y = s*x + b.
Scatter convention: VERTICAL (Gaussian intrinsic scatter in y).

From the terminal (settings in the 'btfr: model' section of the YAML file):
    daneel -i path_to_the_parameters.yaml --btfr model

From Python:
    from daneel.btfr.btfr_generator_class import BTFRGenerator
    BTFRGenerator({"slope": 3.8, "seed": 42}).run()
"""
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# default parameters (every one can be overridden in the YAML file)
DEFAULTS = {
    "slope": 3.8,                   #from Lelli et al. 2019
    "intercept": 2.0,               #Vf = 100 km/s gives Mb ca 10^9.6 Msun
    "sigma_int": 0.10,              #intrinsic vertical scatter [dex]
    "scatter": "vertical",          #only 'vertical' is implemented
    "n_galaxies": 123,              #number of mock galaxies
    "seed": 42,                     #for reproducibility
    "x_range": [1.3, 2.5],          #log10(Vf): Vf from 20 to ca 316 km/s
    "sigma_x_range": [0.01, 0.04],  #sigma_x [dex] (ca 2-9% on Vf)
    "sigma_y_range": [0.05, 0.15],  #sigma_y [dex]
    "output_dir": "output_prova",
    "data_file": "assignment3_taskE_btfr.dat",
    "plot_file": "assignment3_taskE_btfr.png",
    "parameters_file": "assignment3_taskE_parameters.txt",
}


class BTFRGenerator:
    """Generate, save and plot a synthetic BTFR dataset (see DEFAULTS for the keys)."""

    def __init__(self, params=None):
        params = params or {}
        s = {k: (params[k] if params.get(k) is not None else v) for k, v in DEFAULTS.items()}
        try:
            self.slope = float(s["slope"])
            self.intercept = float(s["intercept"])
            self.sigma_int = float(s["sigma_int"])
            self.scatter = str(s["scatter"]).lower()
            self.n = int(s["n_galaxies"])
            self.seed = int(s["seed"])
            self.x_range = tuple(float(v) for v in s["x_range"])
            self.err_x_range = tuple(float(v) for v in s["sigma_x_range"])
            self.err_y_range = tuple(float(v) for v in s["sigma_y_range"])
            self.output_dir = Path(s["output_dir"]).expanduser()
            self.data_file = str(s["data_file"])
            self.plot_file = str(s["plot_file"])
            self.parameters_file = str(s["parameters_file"])
        except (TypeError, ValueError):
            raise ValueError("invalid value in the 'btfr: model' section") from None

        if self.scatter != "vertical":
            raise ValueError("btfr.model.scatter: only 'vertical' is implemented")
        if not 3.0 <= self.slope <= 5.0:
            raise ValueError("btfr.model.slope must be between 3 and 5")
        if self.sigma_int <= 0:
            raise ValueError("btfr.model.sigma_int must be positive")
        if self.n < 50:
            raise ValueError("btfr.model.n_galaxies must be at least 50")

    def generate(self):
        """Draw the mock galaxies; returns x, y, err_x, err_y (observed)."""
        rng = np.random.default_rng(self.seed)
        n = self.n
        # values
        x_true = rng.uniform(*self.x_range, n)
        y_true = self.slope * x_true + self.intercept + rng.normal(0.0, self.sigma_int, n)
        # uncertainties
        err_x = rng.uniform(*self.err_x_range, n)
        err_y = rng.uniform(*self.err_y_range, n)
        x = x_true + rng.normal(0.0, err_x)
        y = y_true + rng.normal(0.0, err_y)
        return x, y, err_x, err_y

    def run(self):
        """Generate the data and save data file, plot and parameters file."""
        x, y, err_x, err_y = self.generate()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        data_path = self.output_dir / self.data_file
        plot_path = self.output_dir / self.plot_file
        pars_path = self.output_dir / self.parameters_file

        # data file
        np.savetxt(data_path, np.column_stack([x, y, err_x, err_y]),
                   header="x=log10(Vf/kms-1) y=log10(Mb/Msun) sigma_x sigma_y", fmt="%.5f")

        # plot
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.errorbar(x, y, xerr=err_x, yerr=err_y, fmt="o", ms=3, color="k",
                    ecolor="gray", lw=0.8, label=f"mock data (N={self.n})")
        xl = np.array([min(x.min(), self.x_range[0]), max(x.max(), self.x_range[1])])
        ax.plot(xl, self.slope * xl + self.intercept, "r-",
                label=f"true: y = {self.slope} x + {self.intercept}")
        ax.set_xlabel(r"$\log_{10}(V_f\,/\,\mathrm{km\,s^{-1}})$")
        ax.set_ylabel(r"$\log_{10}(M_b\,/\,M_\odot)$")
        ax.set_title("Synthetic BTFR")
        ax.legend()
        fig.tight_layout()
        fig.savefig(plot_path, dpi=170)
        plt.close(fig)

        # parameters file
        with open(pars_path, "w") as f:
            f.write("Task E - synthetic BTFR (same as Task A)\n")
            f.write(f"slope = {self.slope}\n")
            f.write(f"intercept = {self.intercept}\n")
            f.write(f"intrinsic scatter = {self.sigma_int} dex\n")
            f.write("scatter convention = vertical (Gaussian in y)\n")
            f.write(f"seed = {self.seed} (numpy.random.default_rng)\n")
            f.write(f"N = {self.n}\n")
            f.write(f"x range = {self.x_range} (Vf ~ {10**self.x_range[0]:.0f}-"
                    f"{10**self.x_range[1]:.0f} km/s)\n")
            f.write(f"sigma_x ~ U{self.err_x_range}, sigma_y ~ U{self.err_y_range} (dex)\n")
            f.write("columns of .dat: x, y, sigma_x, sigma_y\n")

        print(f"Generated {self.n} mock galaxies (seed {self.seed}, y range "
              f"{y.min():.2f} - {y.max():.2f})")
        for p in (data_path, plot_path, pars_path):
            print(f"Saved: {p.resolve()}")
        return x, y, err_x, err_y


if __name__ == "__main__":
    BTFRGenerator().run()