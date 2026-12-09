"""Plotting helpers (ports of plot_datafits.m / plot_chains.m / plot_marginals.m, simplified)."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
BLUE_LIGHT = "#b6d5f8"


def style(ax):
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelcolor=INK)


def datafit(ax, prob, m, logP, color=BLUE, light=BLUE_LIGHT, nsamp=400, rng=None,
            show_init=True, label_data="EPMA Fo"):
    """Data, posterior predictive 95% band, median curve, MAP model and its initial step."""
    rng = rng or np.random.default_rng(0)
    xg = np.linspace(prob.x[0], prob.x[-1], 200)
    if getattr(prob, "ic", "overgrowth") == "resorption" and "resorb" in prob.names_est:
        ax.axvline(prob.x[0], color=GRID, lw=1)
    idx = rng.choice(len(m), size=min(nsamp, len(m)), replace=False)
    curves = np.array([_pred_nat(prob, m[i], xg) for i in idx])
    lo, med, hi = np.percentile(curves, [2.5, 50, 97.5], axis=0)
    ax.fill_between(xg, lo, hi, color=light, lw=0, label="95% posterior band")
    ax.plot(xg, med, color=color, lw=2, label="Median model")
    imap = np.argmax(logP)
    if show_init:
        _, Cinit, _, xgrid = prob.predict_full(m[imap])
        if getattr(prob, "ic", "overgrowth") == "resorption":
            r_um = m[imap][prob.names_est.index("resorb")] if "resorb" in prob.names_est else 0.0
            x0 = prob.x[0] - r_um
            ax.plot([x0, x0, prob.x[-1]], [Cinit[0], Cinit[-1], Cinit[-1]], color=INK2, lw=1.2, ls="--",
                    label="Initial profile (MAP)" + (f", surface at −{r_um:.0f} µm" if r_um > 0.5 else ""))
        else:
            ax.step(xgrid, Cinit, where="post", color=INK2, lw=1.2, ls="--", label="Initial step (MAP)")
    ax.errorbar(prob.x, prob.y, yerr=prob.sigma, fmt="o", ms=5, color=INK, mfc=INK,
                mec="white", mew=1, ecolor=INK2, elinewidth=1, capsize=0, label=label_data, zorder=5)
    style(ax)


def _pred_nat(prob, m_nat, x):
    mf = prob.nominal.copy()
    mf[prob.log10] = 10 ** mf[prob.log10]
    mf[prob.est] = m_nat
    return prob._fwd(prob.forward_vector(mf), np.ascontiguousarray(x, float))


def chains(chain, names, path, log10=None):
    """Trace plots of every walker (stored, post-burn-in)."""
    n = chain.shape[2]
    fig, axs = plt.subplots(n, 1, figsize=(7, 1.4 * n), sharex=True)
    for j, ax in enumerate(np.atleast_1d(axs)):
        ax.plot(chain[:, :, j], color=BLUE, alpha=0.08, lw=0.6)
        ax.set_ylabel(("log10 " if log10 is not None and log10[j] else "") + names[j], fontsize=8, color=INK)
        style(ax)
    np.atleast_1d(axs)[-1].set_xlabel("Stored step (after thinning and burn-in)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def marginals(m, names, path, color=BLUE, transform=None):
    """1-D histograms of each estimated parameter."""
    n = m.shape[1]
    cols = 4
    rows = int(np.ceil(n / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(3 * cols, 2.3 * rows))
    axs = np.atleast_1d(axs).ravel()
    for j in range(n):
        v = m[:, j]
        lab = names[j]
        if transform and lab in transform:
            v, lab = transform[lab](v), transform[lab].__doc__ or lab
        axs[j].hist(v, bins=50, color=color, edgecolor="white", linewidth=0.3)
        axs[j].set_xlabel(lab, color=INK)
        axs[j].set_yticks([])
        style(axs[j])
    for ax in axs[n:]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
