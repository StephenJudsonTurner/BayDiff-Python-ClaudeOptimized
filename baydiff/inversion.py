"""Bayesian inversion: port of baydiff.m + mcmcwrapper.m (+ etci.m, findcore.m).

MCMC uses emcee's affine-invariant stretch move (a=2), the same algorithm as
gwmcmc (Goodman & Weare 2010) used by the MATLAB code. Bookkeeping follows
gwmcmc: ``totalSteps`` proposals in total, split across walkers; every
``thin``-th state stored; the first ``burnfrac`` of stored states discarded.

Two optional extensions (off by default, so the default behaviour matches
Baydiff):

* ``"fO2_mode": "dQFM"`` -- estimate fO2 as an offset from the QFM buffer
  (parameter ``dQFM``), so fO2 follows the buffer as T and P vary. Baydiff
  treats fO2 and T as independent.
* ``"orientation": "isotropic"`` -- estimate the angle gamma between the
  traverse and olivine c with an isotropic prior p(gamma) ~ sin(gamma),
  0-90 deg; alpha/beta are set so the direction cosines are consistent.
  Diffusivity along the traverse depends only on gamma when Da = Db.
"""
import json
import os
import numpy as np
import pandas as pd
import emcee

from .fodiff import fodiff, fodiff_full, fodiff_implicit, fodiff_implicit_full, fodiff_resorb_full

HERE = os.path.dirname(os.path.abspath(__file__))


# --------------------------------------------------------------------------
# Utilities
# --------------------------------------------------------------------------
def qfm_log10_bar(T_C, P_Pa):
    """log10 fO2 (bar) of the QFM buffer (Frost 1991, beta-quartz field)."""
    T = np.asarray(T_C) + 273.15
    P_bar = np.asarray(P_Pa) / 1e5
    return -25096.3 / T + 8.735 + 0.110 * (P_bar - 1.0) / T


def isoutlier_median(v):
    """MATLAB isoutlier default: > 3 scaled MADs from the median."""
    v = np.asarray(v, float)
    med = np.median(v)
    smad = 1.482602218505602 * np.median(np.abs(v - med))
    return np.abs(v - med) > 3.0 * smad


def findcore(fo):
    """Port of findcore.m. Returns 1-based index of first 'core' point."""
    I = isoutlier_median(fo)
    nz = np.flatnonzero(~I)
    if nz.size == 0:
        raise ValueError("No change detected")
    Ifirst = nz[0] + 1
    if Ifirst == len(fo):
        raise ValueError("Change at end of vector")
    sigma = np.std(np.asarray(fo)[Ifirst:], ddof=1) if len(fo) - Ifirst > 1 else np.nan
    return Ifirst, sigma


def etci(X, conf):
    """Port of etci.m for a 1-D or (nparam x nsamples) array.

    Returns DataFrame with columns lower_95, lower_75, upper_75, upper_95
    (for conf=[.75,.95]) using MATLAB's index convention.
    """
    X = np.atleast_2d(X)
    conf = np.atleast_1d(conf)
    n = X.shape[1]
    I = np.maximum(np.round((1 - conf) / 2 * n).astype(int), 1)
    Xs = np.sort(X, axis=1)
    lower = Xs[:, I - 1]           # X(:,I)
    upper = Xs[:, n - I - 1]       # X(:,nsamples-I)
    cols, data = [], []
    for j in range(len(conf))[::-1]:
        cols.append(f"lower_{conf[j]*100:g}")
        data.append(lower[:, j])
    for j in range(len(conf)):
        cols.append(f"upper_{conf[j]*100:g}")
        data.append(upper[:, j])
    return pd.DataFrame(np.column_stack(data), columns=cols)


# --------------------------------------------------------------------------
# Data I/O
# --------------------------------------------------------------------------
def load_coefficients(path=None, element="Fo"):
    if not path or not os.path.exists(path):
        path = os.path.join(HERE, os.path.basename(path or "diffusivitycoefficients.csv"))
    T = pd.read_csv(path, index_col=0, encoding="utf-8-sig")
    row = T.loc[element]
    names = [c for c in T.columns if c.lower().startswith("k")]
    return {k: float(row[k]) for k in names}, names


def load_sheet(path, sheet):
    """Port of loadxlsdata.m (Baydiff spreadsheet layout)."""
    try:
        d = pd.read_excel(path, sheet_name=sheet, header=1)
        if "SAMPLE" not in d.columns:
            raise KeyError
    except (KeyError, ValueError):
        d = pd.read_excel(path, sheet_name=sheet, header=0)
    out = dict(
        samplename=str(d["SAMPLE"].iloc[0]),
        alpha=float(d["alpha"].iloc[0]),
        beta=float(d["beta"].iloc[0]),
        gamma=float(d["gamma"].iloc[0]),
        T=float(d["T (°C)"].iloc[0]),
        p=float(d["P (MPa)"].iloc[0]) * 1e6,
        logfO2=float(d["logfO2 (bars)"].iloc[0]),
    )
    out["fO2"] = 10 ** out["logfO2"] * 1e5
    fo = d["Fo"].to_numpy(float)
    x = d["Dist"].to_numpy(float)
    valid = d["Valid"].to_numpy().astype(bool) if "Valid" in d else np.ones(len(fo), bool)
    keep = valid & ~np.isnan(fo)
    out["x"], out["data"] = x[keep], fo[keep]
    if np.any(np.diff(out["x"]) < 0):
        raise ValueError("Data are not sorted by increasing distance")
    return out


def write_sheet(path, sheet, sample, x, fo, valid, T, P_MPa, logfO2, alpha=90, beta=80, gamma=9):
    """Write a profile in the Baydiff spreadsheet layout (readable by MATLAB too)."""
    n = len(x)
    df = pd.DataFrame({
        "SAMPLE": [sample] * n, "Dist": x, "Fo": fo, "Valid": np.asarray(valid, int),
        "T (°C)": T, "P (MPa)": P_MPa, "logfO2 (bars)": logfO2,
        "alpha": alpha, "beta": beta, "gamma": gamma})
    mode = "a" if os.path.exists(path) else "w"
    kw = dict(if_sheet_exists="replace") if mode == "a" else {}
    with pd.ExcelWriter(path, engine="openpyxl", mode=mode, **kw) as w:
        df.to_excel(w, sheet_name=sheet, index=False)


# --------------------------------------------------------------------------
# Model set-up (mcmcwrapper.m)
# --------------------------------------------------------------------------
class Problem:
    """Holds parameter bookkeeping, priors and the posterior function."""

    def __init__(self, inputs, d, coef=None, coef_names=None):
        self.inputs = inputs
        self.d = d
        if coef is None:
            coef, coef_names = load_coefficients(inputs.get("diffusivityCoefficentFilename"))
        self.fO2_mode = inputs.get("fO2_mode", "absolute")
        # "explicit" = original Baydiff scheme (default, exact parity);
        # "implicit" = Crank-Nicolson, <0.01 Fo from explicit, ~10-50x faster
        self.solver = inputs.get("solver", "explicit")
        self.nt = int(inputs.get("implicitTimeSteps", 200))
        # "overgrowth" = Baydiff step (rim layer of thickness xs on a homogeneous core);
        # "resorption" = no overgrowth: homogeneous crystal, surface held at C_rim,
        #   optionally dissolving inward by `resorb` microns over the diffusion time
        self.ic = inputs.get("initialCondition", "overgrowth")
        self.orientation = inputs.get("orientation", "fixed")
        fo2name = "dQFM" if self.fO2_mode == "dQFM" else "fO2"
        self.pnames = ["T", fo2name, "p", "alpha", "beta", "gamma",
                       "duration", "rim", "core", "xs"] + list(coef_names)
        if self.ic == "resorption":
            self.pnames.append("resorb")
        n = len(self.pnames)
        idx = {p: i for i, p in enumerate(self.pnames)}
        self.idx = idx
        nominal_in = dict(coef)
        nominal_in.update(inputs.get("nominal", {}))

        S = dict(d)
        x, y = np.asarray(d["x"], float), np.asarray(d["data"], float)
        Ichange = None
        if "xs" not in nominal_in:
            Ichange, _ = findcore(y)
            if Ichange == 1:
                Ichange = len(x)
            S["xs"] = x[Ichange - 1] / 2
        S["rim"], S["core"] = y[0], y[-1]
        if self.ic == "resorption":
            S["resorb"] = 20.0   # starting guess (microns); must be inside the bounds
        if self.fO2_mode == "dQFM":
            S["dQFM"] = np.log10(S["fO2"] / 1e5) - qfm_log10_bar(S["T"], S["p"])
        nominal = np.zeros(n)
        for p, i in idx.items():
            if p in nominal_in:
                nominal[i] = nominal_in[p]
            elif p in S:
                nominal[i] = S[p]
        if self.orientation == "isotropic":
            nominal[idx["gamma"]] = nominal_in.get("gamma", 60.0)

        pri = inputs.get("priors", {})
        L = np.full((n, 2), np.nan)
        for p, v in pri.get("UniformBounds", {}).items():
            i = idx[p]
            L[i] = [v[0], v[1]] if v[-1] == "absolute" else [v[0] + nominal[i], v[1] + nominal[i]]
        gstd = np.full(n, np.nan)
        gmean = nominal.copy()
        for p, v in pri.get("Gaussian", {}).get("stdv", {}).items():
            i = idx[p]
            gstd[i] = v[0] if v[-1] == "absolute" else v[0] * nominal[i]
        tails = np.full((n, 3), np.nan)
        for p, v in pri.get("UniformGaussianTails", {}).items():
            i = idx[p]
            lo, hi = (v[0], v[1]) if v[-1] == "absolute" else (v[0] + nominal[i], v[1] + nominal[i])
            tails[i] = [lo, hi, v[2]]  # stored directly as tail std (equivalent to K*(L2-L1))
        if self.orientation == "isotropic":
            L[idx["gamma"]] = [0.0, 90.0]

        # xs bounds (not used by the resorption model)
        if self.ic == "resorption":
            L[idx["xs"]] = [x[0], x[-1]]
            nominal[idx["xs"]] = x[0]
            if "resorb" not in pri.get("UniformBounds", {}):
                L[idx["resorb"]] = [0.0, 100.0]
        elif "xs" not in pri.get("UniformBounds", {}):
            if "xs" not in inputs.get("nominal", {}):
                L[idx["xs"]] = [x[0], x[Ichange - 1]]
            else:
                L[idx["xs"]] = [0, 2 * inputs["nominal"]["xs"]]
        if self.ic != "resorption" and (L[idx["xs"], 0] < x[0] or L[idx["xs"], 1] > x[-1]):
            raise ValueError("xs must be within the range of the data")

        dne = list(inputs.get("doNotEstimate", []))
        if self.ic == "resorption" and "xs" not in dne:
            dne.append("xs")
        if self.orientation == "isotropic":
            dne = [p for p in dne if p != "gamma"] + [p for p in ("alpha", "beta") if p not in dne]
        for p in dne:
            if p not in idx:
                raise ValueError(f"Unknown parameter in doNotEstimate: {p}")
        est = np.array([p not in dne for p in self.pnames])
        bad = (nominal < L[:, 0]) | (nominal > L[:, 1])
        if np.any(bad & est):
            raise ValueError("Nominal value outside bounds for: " +
                             ", ".join(np.array(self.pnames)[bad & est]))
        if np.any(est & np.isnan(L).any(axis=1)):
            raise ValueError("Estimated parameters need UniformBounds: " +
                             ", ".join(np.array(self.pnames)[est & np.isnan(L).any(axis=1)]))

        self.log10 = np.array([p in [q for q in inputs.get("log10params", []) if q] for p in self.pnames])
        if np.any(self.log10 & (~np.isnan(gstd) | ~np.isnan(tails[:, 0]))):
            raise ValueError("Non-uniform priors not supported for log parameters")
        L[self.log10] = np.log10(L[self.log10])
        nominal[self.log10] = np.log10(nominal[self.log10])
        gmean[self.log10] = np.log10(gmean[self.log10])

        self.nominal, self.L, self.est = nominal, L, est
        self.gmean, self.gstd, self.tails = gmean, gstd, tails
        self.names_est = [p for p, e in zip(self.pnames, est) if e]
        self.Le = L[est]
        self.sigma = float(inputs["elementUncertainty"])
        self.x, self.y = x, y
        self.coef_names = list(coef_names)

    # ---- parameter handling -------------------------------------------
    def full(self, m_est):
        m = self.nominal.copy()
        m[self.est] = m_est
        m[self.log10] = 10 ** m[self.log10]
        return m

    def forward_vector(self, mfull):
        i = self.idx
        T, p = mfull[i["T"]], mfull[i["p"]]
        if self.fO2_mode == "dQFM":
            fO2 = 10 ** (qfm_log10_bar(T, p) + mfull[i["dQFM"]]) * 1e5
        else:
            fO2 = mfull[i["fO2"]]
        a, b, g = mfull[i["alpha"]], mfull[i["beta"]], mfull[i["gamma"]]
        if self.orientation == "isotropic":
            a, b = 90.0 - g, 90.0
        k = [mfull[i[c]] for c in self.coef_names]
        duration = mfull[i["duration"]]
        # Steady-state cap (exact, for speed): once t >> L^2/D_min the profile has
        # relaxed to its steady state, so integrating longer changes nothing
        # (slowest mode decays as exp(-pi^2 D t / L^2); at 3 L^2/D_min it is ~e^-30, ~1e-13).
        # Without this, very long durations at high T cost millions of time steps.
        r_um = mfull[i["resorb"]] if self.ic == "resorption" else 0.0
        L = self.x[-1] - self.x[0] + r_um
        K = 1e12 * k[0] * (fO2 / k[1]) ** k[2] * np.exp(-(k[3] + (p - 1e5) * k[4]) / (8.3144 * (T + 273.15)))
        cmax = max(mfull[i["rim"]], mfull[i["core"]])
        orient = (np.cos(np.deg2rad(a)) ** 2 + np.cos(np.deg2rad(b)) ** 2) / 6 + np.cos(np.deg2rad(g)) ** 2
        Dmin = K * 10 ** (k[5] * (0.9 - 0.01 * cmax)) * orient
        if Dmin > 0:
            duration = min(duration, 3 * L * L / Dmin / 86400.0)
        v = [duration, mfull[i["xs"]], T, fO2, p, mfull[i["rim"]], mfull[i["core"]], a, b, g] + k
        if self.ic == "resorption":
            v.append(r_um)
        return np.array(v)

    def _fwd_full(self, v, x):
        x = np.ascontiguousarray(x, float)
        if self.ic == "resorption":
            return fodiff_resorb_full(np.ascontiguousarray(v[:16]), x, float(v[16]), self.nt, 4, 201)
        if self.solver == "implicit":
            return fodiff_implicit_full(v, x, self.nt)
        return fodiff_full(v, x)

    def _fwd(self, v, x):
        if self.ic == "resorption":
            return self._fwd_full(v, x)[0]
        if self.solver == "implicit":
            return fodiff_implicit(v, x, self.nt)
        return fodiff(v, x)

    def predict(self, m_est, x=None):
        return self._fwd(self.forward_vector(self.full(m_est)), self.x if x is None else x)

    def predict_full(self, m_natural):
        """m_natural: estimated params already in natural (non-log) units."""
        m = self.nominal.copy()
        m[self.log10] = 10 ** m[self.log10]
        m[self.est] = m_natural
        return self._fwd_full(self.forward_vector(m), np.asarray(self.x, float))

    # ---- priors & likelihood ------------------------------------------
    def log_prior(self, m_est):
        Le = self.Le
        if np.any(m_est < Le[:, 0]) or np.any(m_est > Le[:, 1]):
            return -np.inf
        lp = 0.0
        e = self.est
        s = self.gstd[e]
        ok = ~np.isnan(s)
        if ok.any():
            lp += np.sum(-0.5 * ((m_est[ok] - self.gmean[e][ok]) / s[ok]) ** 2)
        t = self.tails[e]
        ok = ~np.isnan(t[:, 0])
        if ok.any():
            v, lo, hi, sd = m_est[ok], t[ok, 0], t[ok, 1], t[ok, 2]
            lp += np.sum(np.where(v < lo, -0.5 * ((v - lo) / sd) ** 2, 0.0) +
                         np.where(v > hi, -0.5 * ((v - hi) / sd) ** 2, 0.0))
        if self.orientation == "isotropic":
            g = m_est[self.names_est.index("gamma")]
            lp += np.log(max(np.sin(np.deg2rad(g)), 1e-300))
        return lp

    def log_like(self, m_est):
        C = self.predict(m_est)
        if not np.all(np.isfinite(C)):
            return -np.inf
        return float(np.sum(-0.5 * ((self.y - C) / self.sigma) ** 2))

    def log_prob(self, m_est):
        lp = self.log_prior(m_est)
        if not np.isfinite(lp):
            return -np.inf
        return lp + self.log_like(m_est)

    def initial_ball(self, nwalkers, rng):
        nom = self.nominal[self.est]
        L4 = self.Le.copy()
        miss = np.isnan(L4).any(axis=1)
        L4[miss] = np.column_stack([nom[miss] * 0.95, nom[miss] * 1.05])
        r = 0.2
        while True:
            m0 = nom + rng.standard_normal((nwalkers, len(nom))) * (r * (L4[:, 1] - L4[:, 0]))
            r /= 2
            if np.all((m0 >= self.Le[:, 0]) & (m0 <= self.Le[:, 1])) and \
                    all(np.isfinite(self.log_prob(m)) for m in m0):
                return m0

    def summary(self):
        return pd.DataFrame({"estimate": self.est, "nominal": self.nominal,
                             "lo": self.L[:, 0], "hi": self.L[:, 1], "log10": self.log10},
                            index=self.pnames)


# --------------------------------------------------------------------------
# Run (baydiff.m)
# --------------------------------------------------------------------------
def run(inputs, d, seed=0, progress=False):
    """Run one inversion. Returns dict with samples, logP, stats, problem."""
    prob = Problem(inputs, d)
    ms = inputs["mcmcSettings"]
    nw, thin, burn = int(ms["nWalkers"]), int(ms["thin"]), float(ms["burnfrac"])
    nkeep = int(np.ceil(ms["totalSteps"] / thin / nw))
    nsteps = nkeep * thin
    rng = np.random.default_rng(seed)
    p0 = prob.initial_ball(nw, rng)
    sampler = emcee.EnsembleSampler(nw, p0.shape[1], prob.log_prob,
                                     moves=emcee.moves.StretchMove(a=2.0))
    sampler._random = np.random.mtrand.RandomState(seed)
    sampler.run_mcmc(p0, nsteps, thin_by=1, progress=progress, store=True)
    chain = sampler.get_chain(thin=thin)        # (nkeep, nw, ndim)
    lp = sampler.get_log_prob(thin=thin)
    crop = int(np.ceil(chain.shape[0] * burn))
    chain_all, lp_all = chain[crop:], lp[crop:]
    m = chain_all.reshape(-1, chain_all.shape[2])
    logP = lp_all.reshape(-1)
    bad = logP < logP.max() - np.log(ms["badChainCutoffP"])  # == exp(logP) < max/cut
    pct_removed = 100 * bad.mean()
    m, logP = m[~bad], logP[~bad]
    ilog = prob.log10[prob.est]
    m[:, ilog] = 10 ** m[:, ilog]

    st = etci(m.T, [0.75, 0.95])
    st.index = prob.names_est
    st.insert(2, "median", np.median(m, axis=0))
    st["MAP"] = m[np.argmax(logP)]
    try:
        tau = sampler.get_autocorr_time(quiet=True)
    except Exception:
        tau = np.full(p0.shape[1], np.nan)
    return dict(m=m, logP=logP, stats=st, problem=prob, chain=chain_all,
                lp_chain=lp_all, pct_removed=pct_removed,
                acceptance=float(np.mean(sampler.acceptance_fraction)),
                tau=dict(zip(prob.names_est, tau)), nsteps=nsteps)


def load_inputs(path):
    with open(path) as f:
        return json.load(f)
