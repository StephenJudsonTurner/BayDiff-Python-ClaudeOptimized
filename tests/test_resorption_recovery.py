"""Synthetic test for the no-overgrowth / resorption option: make a profile
with known duration and resorption, add noise, check the inversion recovers it."""
import sys, os, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from baydiff.fodiff import fodiff_resorb_full
from baydiff.inversion import run, load_coefficients, qfm_log10_bar
k, _ = load_coefficients(); kk = [k[f'k{i}'] for i in range(1, 7)]
T, P = 1119.0, 549e6
fO2 = 10 ** (qfm_log10_bar(T, P) + 0.64) * 1e5
x = np.linspace(0, 392, 15)
true = dict(duration=8 * 365.25, resorb=40.0, rim=80.5, core=88.3)
m = np.array([true['duration'], 0, T, fO2, P, true['rim'], true['core'], 90, 90, 0] + kk)
rng = np.random.default_rng(7)
fo = fodiff_resorb_full(m, x, true['resorb'], 600, 4, 401)[0] + 0.1 * rng.standard_normal(x.size)
d = dict(samplename='synthetic', x=x, data=fo, alpha=90, beta=90, gamma=0, T=T, p=P, fO2=fO2)
inputs = dict(element="Fo", elementUncertainty=0.1, initialCondition="resorption", solver="implicit",
              mcmcSettings=dict(totalSteps=float(sys.argv[1]) if len(sys.argv) > 1 else 2e5,
                                nWalkers=64, thin=2, burnfrac=0.3, badChainCutoffP=1e5),
              doNotEstimate=["T", "fO2", "p", "alpha", "beta", "gamma", "k1", "k2", "k3", "k4", "k5", "k6"],
              log10params=["duration"],
              nominal=dict(duration=3 * 365.25, T=T, fO2=fO2, p=P, alpha=90, beta=90, gamma=0),
              priors={"UniformBounds": {"duration": [1, 1e5, "absolute"], "resorb": [0, 150, "absolute"],
                                        "rim": [-4, 4, "relative"], "core": [-4, 4, "relative"]}})
t = time.time(); r = run(inputs, d, seed=3)
print(f"runtime {time.time() - t:.0f} s, acceptance {r['acceptance']:.2f}")
st = r['stats']; print(st.round(3).to_string())
ok = all(st.loc[p, 'lower_95'] <= v <= st.loc[p, 'upper_95'] for p, v in true.items())
print('ALL TRUE VALUES INSIDE 95% CI:', ok)
