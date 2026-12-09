"""Reproduce DEMO_baydiff.m: synthetic profile -> inversion should recover truth."""
import sys, time, json, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from baydiff.fodiff import fodiff
from baydiff.inversion import run, load_coefficients

k, _ = load_coefficients()
ms = dict(T=1450-273.15, fO2=6.3e-4, P=70e6, alpha=90, beta=80, gamma=9,
          duration=20, fo_rim=84, fo_core=88, xs=22)
x = np.linspace(0, 250, 25)
m = [ms['duration'], ms['xs'], ms['T'], ms['fO2'], ms['P'], ms['fo_rim'], ms['fo_core'],
     ms['alpha'], ms['beta'], ms['gamma']] + [k[f'k{i}'] for i in range(1, 7)]
rng = np.random.default_rng(42)
fo = fodiff(np.array(m), x) + 0.03 * rng.standard_normal(x.size)
d = dict(samplename='synthetic', x=x, data=fo, alpha=90, beta=80, gamma=9,
         T=ms['T'], p=ms['P'], fO2=ms['fO2'])
here = os.path.dirname(os.path.abspath(__file__))
inputs = json.load(open(os.path.join(here, '..', 'examples', 'INPUTS_demo.json')))
if len(sys.argv) > 1:
    inputs['mcmcSettings']['totalSteps'] = float(sys.argv[1])
t = time.time()
r = run(inputs, d, seed=1)
print(f"runtime {time.time()-t:.1f} s, acceptance {r['acceptance']:.2f}, removed {r['pct_removed']:.1f}%")
print(r['stats'].round(4).to_string())
truth = dict(duration=20, xs=22, T=ms['T'], fO2=ms['fO2'], p=ms['P'], rim=84, core=88)
ok = all(r['stats'].loc[p, 'lower_95'] <= v <= r['stats'].loc[p, 'upper_95'] for p, v in truth.items())
print('ALL TRUE VALUES INSIDE 95% CI:', ok)
