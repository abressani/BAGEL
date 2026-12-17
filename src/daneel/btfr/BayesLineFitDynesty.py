"""
BayesLineFit_dynesty -- nested-sampling extension of BayesLineFit
=================================================================

Fits  y = a*x + b  to points (x_i, y_i) with Gaussian errors (err_x_i, err_y_i)
in BOTH coordinates plus a Gaussian intrinsic scatter s >= 0, using
dynesty.DynamicNestedSampler.  It returns posteriors for (a, b, s) AND the
Bayesian evidence ln Z (which the emcee version cannot provide).

Based on BayesLineFit (Desmond & Lelli; Lelli et al. 2019, MNRAS 484, 3267,
Appendix A).  Please acknowledge that paper if you use this.

--------------------------------------------------------------------------
LIKELIHOOD (identical convention to BayesLineFit; r_i = y_i - a x_i - b)
--------------------------------------------------------------------------
orthfit=True  (default, scatter ORTHOGONAL to the line; s in orthogonal units)
    d_perp_i^2 = r_i^2 / (1 + a^2)
    var_i      = s^2 + (err_y_i^2 + a^2 err_x_i^2) / (1 + a^2)
    BayesLineFit writes the second term as
        cos^2(theta) err_y^2 + (1 - cos^2(theta)) err_x^2,
        cos^2(theta) = d_perp^2 / r^2 = 1/(1+a^2),
    which is algebraically the same but divides 0/0 when a point sits exactly on
    the line; the closed form used here has no such singularity.

orthfit=False (scatter VERTICAL, in y units)
    var_i = s^2 + err_y_i^2 + a^2 err_x_i^2
    d_i^2 = r_i^2

    ln L = -1/2 * sum_i [ d_i^2/var_i + ln(2 pi var_i) ]

DOCUMENTED DIFFERENCE (vertical case only): the uploaded BayesLineFit code has
    scatter = sqrt(err_y**2 + slope**2 * err_x*err_y + sigma**2)
i.e. a^2 * err_x * err_y.  The error projected onto y is a^2 * err_x**2
(Lelli+19 App. A; the orthogonal branch of the same code is correct), so this
looks like a typo.  The two coincide only if err_x == err_y.  Default here is the
corrected a^2*err_x^2; pass legacy_vertical=True to reproduce the original
expression exactly.

--------------------------------------------------------------------------
PRIORS (nested sampling needs PROPER priors -- the evidence depends on them)
--------------------------------------------------------------------------
BayesLineFit uses hard-edged flat priors: slope and intercept uniform within
ODR-fit +/- 20 sigma (or user bounds), sigma >= 0 with NO upper limit (improper).
We keep exactly that for slope/intercept and cap sigma:
  slope      ~ U[a_ODR - 20 sd_a, a_ODR + 20 sd_a]   (or slope_bounds)
               prior_slope='angle': uniform in arctan(a) over the same range
               (rotation-invariant; recommended for orthogonal fits when the
               slope range is large or spans zero)
  intercept  ~ U[b_ODR - 20 sd_b, b_ODR + 20 sd_b]   (or int_bounds)
  sigma      ~ U[0, sigma_max],  sigma_max = 2 * rms(ODR residuals) by default.
               Non-negativity is built into the prior support.  Intrinsic scatter
               cannot sensibly exceed the observed rms scatter, so the cap
               truncates only likelihood-excluded space; a warning is issued if
               posterior mass reaches the cap.  Flat-in-sigma matches the original.
All priors are flat, so ln(prior) is constant inside the box and the sampler's
prior_transform maps u in [0,1]^3 -> (a, b, s) by inverse CDF.
"""
import sys
import warnings
import numpy as np
import dynesty
from dynesty import utils as dyfunc
from scipy.odr import ODR, Model, RealData
from scipy import stats


def _line(beta, x):
    return beta[0] * x + beta[1]


# ---------------------------------------------------------------- likelihood
def make_loglike(x, y, err_x, err_y, orthfit=True, legacy_vertical=False):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ex2 = np.asarray(err_x, float) ** 2
    ey2 = np.asarray(err_y, float) ** 2
    exy = np.asarray(err_x, float) * np.asarray(err_y, float)

    def loglike(theta):
        a, b, s = theta
        r2 = (y - a * x - b) ** 2
        if orthfit:
            d2 = r2 / (1.0 + a * a)
            var = s * s + (ey2 + a * a * ex2) / (1.0 + a * a)
        else:
            d2 = r2
            var = s * s + ey2 + a * a * (exy if legacy_vertical else ex2)
        if np.any(var <= 0.0):
            return -np.inf
        return -0.5 * np.sum(d2 / var + np.log(2.0 * np.pi * var))

    return loglike


# -------------------------------------------------------------- prior transform
def make_prior_transform(slope_bounds, int_bounds, sigma_max, prior_slope="uniform"):
    smin, smax = slope_bounds
    bmin, bmax = int_bounds
    if prior_slope == "angle":
        t0, t1 = np.arctan(smin), np.arctan(smax)

    def ptform(u):
        if prior_slope == "angle":
            a = np.tan(t0 + u[0] * (t1 - t0))
        else:
            a = smin + u[0] * (smax - smin)
        b = bmin + u[1] * (bmax - bmin)
        s = u[2] * sigma_max          # s >= 0 by construction
        return np.array([a, b, s])

    return ptform


def _q(v, w=None):
    lo, med, hi = np.percentile(v, [16, 50, 84])
    return med, hi - med, lo - med  # median, upper err (+), lower err (-)


# ----------------------------------------------------------------- main routine
def BayesLineFit_dynesty(x, y, err_x=None, err_y=None, orthfit=True,
                         slope_bounds=None, int_bounds=None, sigma_max=None,
                         prior_slope="uniform", legacy_vertical=False,
                         nlive=500, dlogz_init=0.01, maxiter=None, seed=None,
                         pool=None, queue_size=None,
                         outfile_chain="outchain_dynesty.dat",
                         outfile_bestfit="bestfitvalues_dynesty.txt",
                         outplot_corner="cornerplot_dynesty",
                         outplot_bestfit="bestfitplot_dynesty",
                         outplot_run="runplot_dynesty", plotpdf=True, quiet=False, prefix=""):
    """Returns (a, b, s, sobs, results) with a,b,s = [ML, median, +err, -err]
    (same layout as BayesLineFit) and results = dynesty Results (with .logz).

    prefix: string put in front of every output file NAME (e.g. "assignment3_taskC_"
            gives assignment3_taskC_cornerplot_dynesty.png). Any directory part of a
            file name is kept. Set an outfile/outplot to None to suppress it."""
    import os
    def _pf(name):
        if not name or not prefix:
            return name
        d, f = os.path.split(name)
        return os.path.join(d, prefix + f)
    outfile_chain, outfile_bestfit = _pf(outfile_chain), _pf(outfile_bestfit)
    outplot_corner, outplot_bestfit, outplot_run = _pf(outplot_corner), _pf(outplot_bestfit), _pf(outplot_run)
    x, y = np.asarray(x, float), np.asarray(y, float)
    err_x = np.abs(x) / 1e10 if err_x is None else np.broadcast_to(np.asarray(err_x, float), x.shape).copy()
    err_y = np.abs(y) / 1e10 if err_y is None else np.broadcast_to(np.asarray(err_y, float), y.shape).copy()
    if np.any(err_x < 0) or np.any(err_y < 0):
        raise ValueError("Negative measurement errors.")
    if np.sum(err_x) == 0.:
        err_x = np.abs(x) / 1e10
    if np.sum(err_y) == 0.:
        err_y = np.abs(y) / 1e10

    # ---- ODR initial fit: used only to centre the prior box (as in BayesLineFit)
    odr = ODR(RealData(x, y, err_x, err_y), Model(_line), [1, 1])
    odr.set_job(fit_type=0)
    out = odr.run()
    a_odr, b_odr = out.beta
    sa, sb = out.sd_beta
    if np.isnan(a_odr) or np.isnan(b_odr):
        sys.exit("SEVERE ERROR: initial ODR fit failed; check inputs.")
    rms_odr = np.sqrt(np.mean((y - a_odr * x - b_odr) ** 2))
    if slope_bounds is None:
        slope_bounds = (a_odr - 20 * sa, a_odr + 20 * sa)
    if int_bounds is None:
        int_bounds = (b_odr - 20 * sb, b_odr + 20 * sb)
    if sigma_max is None:
        sigma_max = 2.0 * rms_odr
    slope_bounds = tuple(float(v) for v in slope_bounds)
    int_bounds = tuple(float(v) for v in int_bounds)

    loglike = make_loglike(x, y, err_x, err_y, orthfit, legacy_vertical)
    ptform = make_prior_transform(slope_bounds, int_bounds, sigma_max, prior_slope)

    rstate = np.random.default_rng(seed)
    sampler = dynesty.DynamicNestedSampler(loglike, ptform, ndim=3, nlive=nlive,
                                           rstate=rstate, pool=pool, queue_size=queue_size)
    kw = {} if maxiter is None else {"maxiter": maxiter}
    sampler.run_nested(dlogz_init=dlogz_init, print_progress=not quiet, **kw)
    res = sampler.results

    # ---- equal-weight posterior samples
    w = res.importance_weights()
    samples = dyfunc.resample_equal(res.samples, w, rstate=rstate)
    i_ml = np.argmax(res.logl)
    a_ML, b_ML, s_ML = res.samples[i_ml]
    ML = res.logl[i_ml]
    a_med, a_up, a_dw = _q(samples[:, 0])
    b_med, b_up, b_dw = _q(samples[:, 1])
    s_med, s_up, s_dw = _q(samples[:, 2])

    if np.percentile(samples[:, 2], 99) > 0.9 * sigma_max:
        warnings.warn("Scatter posterior reaches the upper prior bound sigma_max=%.4g; "
                      "increase sigma_max." % sigma_max)
    for name, v, (lo, hi) in (("slope", samples[:, 0], slope_bounds), ("intercept", samples[:, 1], int_bounds)):
        if np.percentile(v, 0.5) < lo + 0.02 * (hi - lo) or np.percentile(v, 99.5) > hi - 0.02 * (hi - lo):
            warnings.warn("%s posterior touches its prior bound; widen the bounds." % name)

    res_ML = y - a_ML * x - b_ML
    rms_ML = np.sqrt(np.mean(res_ML ** 2))
    rms_ML_orth = np.sqrt(np.mean(res_ML ** 2 / (a_ML ** 2 + 1)))
    sobs = rms_ML_orth if orthfit else rms_ML

    # ---- output
    lines = [
        "Scatter convention: %s (s in %s units)" % (
            "ORTHOGONAL" if orthfit else "VERTICAL (legacy a^2*err_x*err_y term)" if legacy_vertical else "VERTICAL",
            "orthogonal-distance" if orthfit else "y"),
        "Prior: slope U%s (%s), intercept U%s, sigma U[0, %.4g]" % (
            tuple(round(v, 4) for v in slope_bounds), prior_slope,
            tuple(round(v, 4) for v in int_bounds), sigma_max),
        "ln Z = %.4f +/- %.4f" % (res.logz[-1], res.logzerr[-1]),
        "Maximum ln L: %.4g" % ML,
        "Slope (ML, median, upper error, lower error): %.4g; %.4g; +%.4g; %.4g" % (a_ML, a_med, a_up, a_dw),
        "Intercept (ML, median, upper error, lower error): %.4g; %.4g; +%.4g; %.4g" % (b_ML, b_med, b_up, b_dw),
        "Intrinsic scatter (ML, median, upper error, lower error): %.4g; %.4g; +%.4g; %.4g" % (s_ML, s_med, s_up, s_dw),
        "ML rms observed scatter (vertical): %.4g" % rms_ML,
        "ML rms observed scatter (orthogonal): %.4g" % rms_ML_orth,
        "Likelihood calls: %d; samples: %d; sampling efficiency: %.1f%%" % (
            np.sum(res.ncall), len(res.samples), res.eff),
    ]
    if not quiet:
        print("\n".join(lines))
    if outfile_bestfit:
        P, S, K = stats.pearsonr(x, y), stats.spearmanr(x, y), stats.kendalltau(x, y)
        with open(outfile_bestfit, "w") as f:
            f.write("Pearson r: %f; p-value: %f\nSpearman rho: %f; p-value: %f\nKendall tau: %f; p-value: %f\n"
                    % (P[0], P[1], S[0], S[1], K[0], K[1]))
            f.write("\n".join(lines) + "\n")
    if outfile_chain:
        np.savetxt(outfile_chain, samples, header="slope intercept sigma  (equal-weight posterior samples)")

    ext = ".pdf" if plotpdf else ".png"
    if outplot_corner or outplot_bestfit or outplot_run:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    if outplot_corner:
        import corner
        fig = corner.corner(samples, labels=["Slope", "Intercept", "Intrinsic Scatter"],
                            quantiles=[0.16, 0.5, 0.84], show_titles=True,
                            levels=(1 - np.exp(-0.5), 1 - np.exp(-2.0)))
        fig.savefig(outplot_corner + ext, dpi=200)
        plt.close(fig)
    if outplot_bestfit:
        # styled to match btfr_generator.py
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.errorbar(x, y, xerr=err_x, yerr=err_y, fmt="o", ms=3, color="k",
                    ecolor="gray", lw=0.8, label=f"mock data (N={len(x)})", zorder=2)
        xl = np.array([x.min(), x.max()])
        d = s_med * np.sqrt(1 + a_med ** 2) if orthfit else s_med   # vertical half-width of band
        ax.plot(xl, a_med * xl + b_med, "r--", zorder=3,
                label=f"fit: y = {a_med:.3f} x + {b_med:.3f}")
        ax.fill_between(xl, a_med * xl + b_med - d, a_med * xl + b_med + d, color="r",
                        alpha=0.12, zorder=0, label=r"$\pm$ intrinsic scatter (median)")
        # 68% credible band of the LINE itself: percentiles of a*x+b over the posterior samples
        xg = np.linspace(xl[0], xl[1], 200)
        yg = samples[:, 0][:, None] * xg[None, :] + samples[:, 1][:, None]
        lo, hi = np.percentile(yg, [16, 84], axis=0)
        ax.fill_between(xg, lo, hi, color="r", alpha=0.45, zorder=1, lw=0,
                        label="68% credible band (line)")
        ax.set_xlabel(r"$\log_{10}(V_f\,/\,\mathrm{km\,s^{-1}})$")
        ax.set_ylabel(r"$\log_{10}(M_b\,/\,M_\odot)$")
        ax.set_title("BTFR fit (dynesty)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(outplot_bestfit + ext, dpi=170)
        plt.close(fig)
    if outplot_run:
        from dynesty import plotting as dyplot
        fig, _ = dyplot.runplot(res)
        fig.savefig(outplot_run + ext)
        plt.close(fig)

    a = [a_ML, a_med, a_up, a_dw]
    b = [b_ML, b_med, b_up, b_dw]
    s = [s_ML, s_med, s_up, s_dw]
    return a, b, s, sobs, res


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="BayesLineFit with dynesty DynamicNestedSampler")
    p.add_argument("datafile", nargs="?", default="../../../../Assignment3/assignment3_taskA_btfr.dat", help="columns: x y err_x err_y")
    p.add_argument("--vert", action="store_true", help="vertical scatter (default orthogonal)")
    p.add_argument("--legacy-vertical", action="store_true")
    p.add_argument("--nlive", type=int, default=500)
    p.add_argument("--angle-prior", action="store_true")
    p.add_argument("--slope-bounds", nargs=2, type=float)
    p.add_argument("--int-bounds", nargs=2, type=float)
    p.add_argument("--sigma-max", type=float)
    p.add_argument("--seed", type=int)
    p.add_argument("--prefix", default="", help="prefix for all output file names, e.g. assignment3_taskC_")
    A = p.parse_args()
    X, Y, EX, EY = np.loadtxt(A.datafile, unpack=True)
    BayesLineFit_dynesty(X, Y, EX, EY, orthfit=not A.vert, slope_bounds=A.slope_bounds,
                         int_bounds=A.int_bounds, sigma_max=A.sigma_max,
                         prior_slope="angle" if A.angle_prior else "uniform",
                         legacy_vertical=A.legacy_vertical, nlive=A.nlive, seed=A.seed, plotpdf=False, prefix=A.prefix)
