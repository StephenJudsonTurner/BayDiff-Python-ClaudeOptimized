"""Compare baydiff.fodiff with the original MATLAB fodiff.m run in GNU Octave.

Usage: python tests/test_fodiff_parity.py /path/to/original/baydiff/src  (clone of https://code.usgs.gov/vsc/petro/tools/baydiff)
(needs `octave` on PATH). Prints the max |difference| in Fo for 13 random cases.
"""
import sys, os, json, subprocess, tempfile
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from baydiff.fodiff import fodiff

src = sys.argv[1] if len(sys.argv) > 1 else "baydiff_matlab/src"
rng = np.random.default_rng(1)
k = [6.16595001861480E-10, 1.00E-07, 0.166666667, 201000, 7.00E-06, 3]
cases = []
for i in range(12):
    x = np.unique(np.round(np.sort(np.r_[0, rng.uniform(0, 300, rng.integers(15, 40)), 300 + rng.uniform(0, 200)]), 2))
    m = [rng.uniform(0.5, 200), rng.uniform(0.15, 0.8) * x[-1], rng.uniform(1000, 1200), 10 ** rng.uniform(-5, -2),
         rng.uniform(2e7, 2e8), rng.uniform(70, 82), rng.uniform(83, 90), rng.uniform(0, 90), rng.uniform(0, 90),
         rng.uniform(0, 90)] + k
    cases.append((np.array(m, float), x))
cases.append((np.array([20, 22, 1450 - 273.15, 6.3e-4, 70e6, 84, 88, 90, 80, 9] + k, float), np.linspace(0, 250, 25)))
with tempfile.TemporaryDirectory() as td:
    out = os.path.join(td, 'out.txt')
    with open(os.path.join(td, 'run.m'), 'w') as f:
        f.write(f"addpath('{src}');\nfid=fopen('{out}','w');\n")
        for m, x in cases:
            f.write("C=fodiff([%s],[%s]');fprintf(fid,'%%.15g ',C);fprintf(fid,'\\n');\n" %
                    (" ".join(repr(float(v)) for v in m), " ".join(repr(float(v)) for v in x)))
        f.write("fclose(fid);\n")
    subprocess.run(['octave', '--no-gui', '-q', os.path.join(td, 'run.m')], check=True)
    ref = [np.array(l.split(), float) for l in open(out)]
worst = max(np.max(np.abs(fodiff(m, x) - r)) for (m, x), r in zip(cases, ref))
print(f"max |Python - MATLAB| over {len(cases)} cases: {worst:.2e} Fo")
assert worst < 1e-9
