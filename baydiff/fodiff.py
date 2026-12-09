"""Forward model: 1-D finite-difference forsterite diffusion in olivine.

Line-for-line port of ``fodiff.m`` from USGS Baydiff (Anderson & Lynn, 2024),
compiled with numba for speed. Interpolation to the observation points uses a
port of MATLAB's ``interp1(...,'pchip')`` so results match the MATLAB code.
"""
import numpy as np
from numba import njit

R_GAS = 8.3144  # J/mol/K, as in the original


@njit(cache=True)
def _sign(a):
    if a > 0:
        return 1.0
    elif a < 0:
        return -1.0
    return 0.0


@njit(cache=True)
def _pchip_end_slope(h1, h2, del1, del2):
    # MATLAB pchip endpoint formula (non-centered, shape-preserving, 3-point)
    d = ((2.0 * h1 + h2) * del1 - h1 * del2) / (h1 + h2)
    if _sign(d) != _sign(del1):
        d = 0.0
    elif _sign(del1) != _sign(del2) and abs(d) > abs(3.0 * del1):
        d = 3.0 * del1
    return d


@njit(cache=True)
def pchip_interp(x, y, xq):
    """MATLAB-compatible pchip interpolation (x strictly increasing, n>=3)."""
    n = x.shape[0]
    h = np.empty(n - 1)
    delta = np.empty(n - 1)
    for k in range(n - 1):
        h[k] = x[k + 1] - x[k]
        delta[k] = (y[k + 1] - y[k]) / h[k]
    d = np.zeros(n)
    for k in range(1, n - 1):
        if _sign(delta[k - 1]) * _sign(delta[k]) > 0:
            w1 = 2.0 * h[k] + h[k - 1]
            w2 = h[k] + 2.0 * h[k - 1]
            d[k] = (w1 + w2) / (w1 / delta[k - 1] + w2 / delta[k])
    d[0] = _pchip_end_slope(h[0], h[1], delta[0], delta[1])
    d[n - 1] = _pchip_end_slope(h[n - 2], h[n - 3], delta[n - 2], delta[n - 3])

    out = np.empty(xq.shape[0])
    for q in range(xq.shape[0]):
        xv = xq[q]
        # locate interval (clamped, extrapolates with end polynomials like MATLAB)
        k = np.searchsorted(x, xv, side="right") - 1
        if k < 0:
            k = 0
        if k > n - 2:
            k = n - 2
        hk = h[k]
        s = xv - x[k]
        c = (3.0 * delta[k] - 2.0 * d[k] - d[k + 1]) / hk
        b = (d[k] - 2.0 * delta[k] + d[k + 1]) / (hk * hk)
        out[q] = y[k] + s * (d[k] + s * (c + s * b))
    return out


@njit(cache=True)
def _choose_grid(x0, x1, xs):
    """Pick nx in 50..70 that best centres xs between two grid nodes."""
    best_n = 50
    best_K = np.inf
    for n in range(50, 71):
        x = np.linspace(x0, x1, n)
        I = np.argmin(np.abs(x - xs))
        t1 = abs(x[I] - xs)
        if (xs - x[I]) >= 0:
            if I + 1 >= n:
                t2 = np.inf  # MATLAB would error here; xs is bounded away from the end
            else:
                t2 = x[I + 1] - xs
        else:
            t2 = xs - x[I - 1]
        mn = min(t1, t2)
        K = max(t1, t2) / mn if mn > 0 else np.inf
        if K < best_K:  # strict: first minimum wins, like MATLAB min()
            best_K = K
            best_n = n
    return best_n


@njit(cache=True)
def fodiff_full(m, xObs):
    """Run the model. Returns (C_at_xObs, C_init_grid, C_final_grid, x_grid).

    m = [duration(days), xs(um), T(C), fO2(Pa), P(Pa), C_rim, C_core,
         alpha, beta, gamma, k1..k6]
    """
    duration = m[0] * 86400.0
    xs = m[1]
    T = m[2] + 273.15
    fO2 = m[3]
    P = m[4]
    C_rim = m[5]
    C_core = m[6]
    alpha = m[7]
    beta = m[8]
    gamma = m[9]
    D0 = m[10]
    k2 = m[11]
    k3 = m[12]
    Q = m[13]
    k5 = m[14]
    k6 = m[15]

    nx = _choose_grid(xObs[0], xObs[-1], xs)
    x = np.linspace(xObs[0], xObs[-1], nx)
    dx = (x[-1] - x[0]) / (nx - 1)

    C_init = np.empty(nx)
    for i in range(nx):
        C_init[i] = C_rim if x[i] <= xs else C_core

    K = 1e12 * D0 * (fO2 / k2) ** k3 * np.exp(-(Q + (P - 100000.0) * k5) / (R_GAS * T))

    # Stability-limited time step. The original hard-codes exponent 3 here
    # (equal to k6 in the shipped coefficient file).
    maxDc = 0.0
    for i in range(nx):
        v = K * 10.0 ** (3.0 * (0.9 - 0.01 * C_init[i]))
        if v > maxDc:
            maxDc = v
    dtmax = 0.45 * dx * dx / maxDc
    nTimeSteps = duration / dtmax
    nsteps = int(np.ceil(nTimeSteps)) + 1  # length(tvec) in MATLAB
    if nsteps > 1:
        dt = duration / (nsteps - 1)
    else:
        dt = 0.0  # max(diff([])) is empty in MATLAB; duration==0 means no evolution

    Ka = np.cos(np.deg2rad(alpha)) ** 2
    Kb = np.cos(np.deg2rad(beta)) ** 2
    Kg = np.cos(np.deg2rad(gamma)) ** 2

    C = C_init.copy()
    C_old = np.empty(nx)
    Dt = np.empty(nx)
    # NOTE: the MATLAB loop runs length(tvec) = ceil(n)+1 iterations, i.e. one
    # step more than `duration` strictly requires. Reproduced for parity.
    for _ in range(nsteps):
        for i in range(nx):
            C_old[i] = C[i]
        for i in range(nx):
            Dc = K * 10.0 ** (k6 * (0.9 - 0.01 * C_old[i]))
            Dab = Dc / 6.0
            Dt[i] = Dab * Ka + Dab * Kb + Dc * Kg
        for i in range(1, nx - 1):
            hh = x[i] - x[i - 1]
            C[i] = C_old[i] + dt / (hh * hh) * (
                (Dt[i + 1] - Dt[i]) * (C_old[i + 1] - C_old[i])
                + Dt[i] * (C_old[i + 1] - 2.0 * C_old[i] + C_old[i - 1])
            )
        C[0] = C_init[0]
        C[nx - 1] = C_init[nx - 1]

    Cobs = pchip_interp(x, C, xObs)
    return Cobs, C_init, C, x


def fodiff(m, xObs):
    """Forsterite at observation distances (same signature as fodiff.m)."""
    m = np.ascontiguousarray(m, dtype=np.float64)
    xObs = np.ascontiguousarray(xObs, dtype=np.float64).ravel()
    return fodiff_full(m, xObs)[0]


# Order of the forward-model vector (fodiffwrapper's params.forwardmodel.pNames)
FORWARD_PNAMES = ["duration", "xs", "T", "fO2", "p", "rim", "core",
                  "alpha", "beta", "gamma", "k1", "k2", "k3", "k4", "k5", "k6"]


# --------------------------------------------------------------------------
# Optional fast solver (not in the MATLAB original)
# --------------------------------------------------------------------------
@njit(cache=True)
def _thomas(a, b, c, d, n):
    """Solve tridiagonal system (a: sub, b: diag, c: super) in place-safe copies."""
    cp = np.empty(n)
    dp = np.empty(n)
    cp[0] = c[0] / b[0]
    dp[0] = d[0] / b[0]
    for i in range(1, n):
        den = b[i] - a[i] * cp[i - 1]
        cp[i] = c[i] / den if i < n - 1 else 0.0
        dp[i] = (d[i] - a[i] * dp[i - 1]) / den
    out = np.empty(n)
    out[n - 1] = dp[n - 1]
    for i in range(n - 2, -1, -1):
        out[i] = dp[i] - cp[i] * out[i + 1]
    return out


@njit(cache=True)
def fodiff_implicit_full(m, xObs, nt_max=200, n_euler=4):
    """Same model as fodiff_full, solved with Crank-Nicolson time stepping.

    Unconditionally stable, so at most `nt_max` time steps are used whatever
    the duration (the explicit scheme needs ~ D t / (0.45 dx^2) steps). Same
    grid, initial step, boundary conditions, diffusivity law and pchip output
    as the original, and the same spatial stencil
    (Dt(i+1)-Dt(i))(C(i+1)-C(i)) + Dt(i)(C(i+1)-2C(i)+C(i-1)),
    so the two solvers differ only in time stepping.
    D is evaluated at the half-step (predictor-corrector). The first
    `n_euler` steps use backward Euler (Rannacher start-up) to damp the
    oscillations Crank-Nicolson otherwise produces from a step function.
    Time steps grow geometrically, because the profile changes fastest at
    early times. If the explicit scheme would need fewer than `nt_max`
    steps, the explicit solver is used instead (exact parity).
    """
    duration = m[0] * 86400.0
    xs = m[1]
    T = m[2] + 273.15
    fO2 = m[3]
    P = m[4]
    C_rim = m[5]
    C_core = m[6]
    alpha = m[7]
    beta = m[8]
    gamma = m[9]
    D0 = m[10]
    k2 = m[11]
    k3 = m[12]
    Q = m[13]
    k5 = m[14]
    k6 = m[15]

    nx = _choose_grid(xObs[0], xObs[-1], xs)
    x = np.linspace(xObs[0], xObs[-1], nx)
    dx = (x[-1] - x[0]) / (nx - 1)
    C_init = np.empty(nx)
    for i in range(nx):
        C_init[i] = C_rim if x[i] <= xs else C_core
    K = 1e12 * D0 * (fO2 / k2) ** k3 * np.exp(-(Q + (P - 100000.0) * k5) / (R_GAS * T))
    maxDc = 0.0
    for i in range(nx):
        v = K * 10.0 ** (3.0 * (0.9 - 0.01 * C_init[i]))
        if v > maxDc:
            maxDc = v
    n_explicit = np.ceil(duration / (0.45 * dx * dx / maxDc)) + 1
    if n_explicit <= nt_max:
        return fodiff_full(m, xObs)

    Ka = np.cos(np.deg2rad(alpha)) ** 2
    Kb = np.cos(np.deg2rad(beta)) ** 2
    Kg = np.cos(np.deg2rad(gamma)) ** 2
    orient = (Ka + Kb) / 6.0 + Kg

    # geometric time steps: dt_j = dt0 * r^j, sum = duration
    nt = nt_max
    r = 1.05
    dt0 = duration * (r - 1.0) / (r ** nt - 1.0)

    C = C_init.copy()
    Cmid = np.empty(nx)
    D = np.empty(nx)
    a = np.zeros(nx)
    b = np.ones(nx)
    c = np.zeros(nx)
    rhs = np.empty(nx)
    inv_dx2 = 1.0 / (dx * dx)
    dt = dt0
    for j in range(nt):
        theta = 1.0 if j < n_euler else 0.5
        # two passes: predictor with D(C_old), corrector with D at half-step
        for i in range(nx):
            Cmid[i] = C[i]
        for it in range(2):
            for i in range(nx):
                D[i] = K * 10.0 ** (k6 * (0.9 - 0.01 * Cmid[i])) * orient
            for i in range(1, nx - 1):
                # Baydiff's stencil: [(D[i+1]-D[i])(C[i+1]-C[i]) + D[i](C[i+1]-2C[i]+C[i-1])]/dx^2
                # = [D[i+1](C[i+1]-C[i]) - D[i](C[i]-C[i-1])]/dx^2
                Dp = D[i + 1] * inv_dx2
                Dm = D[i] * inv_dx2
                a[i] = -theta * dt * Dm
                c[i] = -theta * dt * Dp
                b[i] = 1.0 + theta * dt * (Dp + Dm)
                rhs[i] = C[i] + (1.0 - theta) * dt * (Dp * (C[i + 1] - C[i]) - Dm * (C[i] - C[i - 1]))
            a[0] = 0.0; b[0] = 1.0; c[0] = 0.0; rhs[0] = C_init[0]
            a[nx - 1] = 0.0; b[nx - 1] = 1.0; c[nx - 1] = 0.0; rhs[nx - 1] = C_init[nx - 1]
            Cnew = _thomas(a, b, c, rhs, nx)
            for i in range(nx):
                Cmid[i] = 0.5 * (C[i] + Cnew[i])
        for i in range(nx):
            C[i] = Cnew[i]
        dt *= r

    Cobs = pchip_interp(x, C, xObs)
    return Cobs, C_init, C, x


def fodiff_implicit(m, xObs, nt_max=200):
    m = np.ascontiguousarray(m, dtype=np.float64)
    xObs = np.ascontiguousarray(xObs, dtype=np.float64).ravel()
    return fodiff_implicit_full(m, xObs, nt_max)[0]


# --------------------------------------------------------------------------
# Alternative initial condition: no overgrowth, optional resorption
# --------------------------------------------------------------------------
@njit(cache=True)
def fodiff_resorb_full(m, xObs, r_um, nt=200, n_euler=4, nx=121):
    """No-overgrowth model with optional dissolution (resorption) of the rim.

    At t = 0 the crystal is homogeneous (Fo = C_core) and extends r_um
    beyond today's rim (x = xObs[0]). Its surface is held at C_rim
    (equilibrium with the melt) and retreats at a constant rate from
    x = xObs[0] - r_um to x = xObs[0] over the diffusion time. The inner
    boundary (last data point) is held at C_core, as in fodiff.
    r_um = 0 is pure diffusion into a homogeneous crystal from a
    fixed-composition surface (no overgrowth, no resorption).

    The moving surface is handled exactly with a Landau transform,
    xi = (x - s(t)) / (X - s(t)) on [0, 1], which adds an advection term:
        du/dt = (1/l^2) d/dxi (D du/dxi) + (s'(1 - xi)/l) du/dxi,  l = X - s.
    Diffusion uses the Baydiff stencil; advection a central difference.
    Crank-Nicolson time stepping (backward-Euler start-up, geometric steps),
    with D and l at the half step. m[1] (xs) is ignored.
    Returns (C_at_xObs, C_init_grid, C_final_grid, x_grid_final); C_init is
    on the initial grid, which is x_grid_final shifted outward (see x_init).
    """
    duration = m[0] * 86400.0
    T = m[2] + 273.15
    fO2 = m[3]
    P = m[4]
    C_rim = m[5]
    C_core = m[6]
    Ka = np.cos(np.deg2rad(m[7])) ** 2
    Kb = np.cos(np.deg2rad(m[8])) ** 2
    Kg = np.cos(np.deg2rad(m[9])) ** 2
    D0, k2, k3, Q, k5, k6 = m[10], m[11], m[12], m[13], m[14], m[15]
    orient = (Ka + Kb) / 6.0 + Kg
    K = 1e12 * D0 * (fO2 / k2) ** k3 * np.exp(-(Q + (P - 100000.0) * k5) / (R_GAS * T))

    X = xObs[-1]
    s0 = xObs[0] - r_um
    xi = np.linspace(0.0, 1.0, nx)
    dxi = 1.0 / (nx - 1)
    C_init = np.empty(nx)
    for i in range(nx):
        C_init[i] = C_core
    C_init[0] = C_rim
    C = C_init.copy()
    xfin = xObs[0] + xi * (X - xObs[0])
    if duration <= 0:
        return pchip_interp(xfin, C, xObs), C_init, C, xfin
    sdot = r_um / duration

    rr = 1.05
    dt = duration * (rr - 1.0) / (rr ** nt - 1.0)
    Cmid = np.empty(nx)
    Cnew = np.empty(nx)
    D = np.empty(nx)
    a = np.zeros(nx)
    b = np.ones(nx)
    c = np.zeros(nx)
    rhs = np.empty(nx)
    inv_dxi2 = 1.0 / (dxi * dxi)
    t = 0.0
    for j in range(nt):
        theta = 1.0 if j < n_euler else 0.5
        tm = min(t + 0.5 * dt, duration)
        l = X - (s0 + sdot * tm)
        for i in range(nx):
            Cmid[i] = C[i]
        for it in range(2):
            for i in range(nx):
                D[i] = K * 10.0 ** (k6 * (0.9 - 0.01 * Cmid[i])) * orient
            for i in range(1, nx - 1):
                Dp = D[i + 1] * inv_dxi2 / (l * l)
                Dm = D[i] * inv_dxi2 / (l * l)
                v = sdot * (1.0 - xi[i]) / l / (2.0 * dxi)     # coefficient on (u[i+1]-u[i-1])
                lo = Dm - v
                up = Dp + v
                a[i] = -theta * dt * lo
                c[i] = -theta * dt * up
                b[i] = 1.0 + theta * dt * (Dp + Dm)
                rhs[i] = C[i] + (1.0 - theta) * dt * (up * C[i + 1] - (Dp + Dm) * C[i] + lo * C[i - 1])
            a[0] = 0.0; b[0] = 1.0; c[0] = 0.0; rhs[0] = C_rim
            a[nx - 1] = 0.0; b[nx - 1] = 1.0; c[nx - 1] = 0.0; rhs[nx - 1] = C_core
            Cnew = _thomas(a, b, c, rhs, nx)
            for i in range(nx):
                Cmid[i] = 0.5 * (C[i] + Cnew[i])
        for i in range(nx):
            C[i] = Cnew[i]
        t += dt
        dt *= rr
    return pchip_interp(xfin, C, xObs), C_init, C, xfin
