"""Write examples/synthetic_data_with_noise.xlsx (same as DEMO_baydiff.m) for run_baydiff.py."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from baydiff.fodiff import fodiff
from baydiff.inversion import load_coefficients, write_sheet
k, _ = load_coefficients()
T, fO2, P = 1450 - 273.15, 6.3e-4, 70e6
x = np.linspace(0, 250, 25)
m = [20, 22, T, fO2, P, 84, 88, 90, 80, 9] + [k[f'k{i}'] for i in range(1, 7)]
fo = fodiff(np.array(m), x) + 0.03 * np.random.default_rng(0).standard_normal(x.size)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'synthetic_data_with_noise.xlsx')
write_sheet(out, 'Low noise 1', 'Low noise 1', x, fo, np.ones(x.size), T, P / 1e6, np.log10(fO2 / 1e5), 90, 80, 9)
print('wrote', out)
