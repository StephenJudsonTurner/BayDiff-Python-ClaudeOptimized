"""Accuracy/speed of the optional Crank-Nicolson solver vs the original explicit scheme."""
import sys, os, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from baydiff.fodiff import fodiff, fodiff_implicit
from baydiff.inversion import load_coefficients
k, _ = load_coefficients(); kk = [k[f'k{i}'] for i in range(1, 7)]
for nt in [int(a) for a in (sys.argv[1:] or [100, 200, 400])]:
    rng = np.random.default_rng(3); errs = []; te = ti = 0
    for _ in range(80):
        L = rng.choice([392., 810.]); n = 7 if L < 400 else 11
        x = np.linspace(0, L, n); xs = rng.uniform(0.02, 0.6) * L; g = rng.uniform(0, 90)
        m = np.array([10 ** rng.uniform(-0.5, 2.7) * 365.25, xs, 1119 + rng.uniform(-30, 0),
                      10 ** rng.uniform(-3.6, -2.2), 549e6, rng.uniform(79, 82), rng.uniform(87.5, 89),
                      90 - g, 90, g] + kk)
        fodiff(m, x); fodiff_implicit(m, x, nt)
        t = time.perf_counter(); a = fodiff(m, x); te += time.perf_counter() - t
        t = time.perf_counter(); b = fodiff_implicit(m, x, nt); ti += time.perf_counter() - t
        errs.append(np.max(np.abs(a - b)))
    e = np.array(errs)
    print(f"nt={nt}: max |implicit - explicit| {e.max():.4f} Fo, 95th pct {np.percentile(e, 95):.4f}, "
          f"median {np.median(e):.5f}; speed-up x{te / ti:.0f}")
