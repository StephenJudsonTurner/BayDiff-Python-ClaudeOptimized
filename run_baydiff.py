"""Command-line equivalent of baydiff.m:  python run_baydiff.py INPUTS.json

Reads the same JSON settings file as the MATLAB code (dataFile, sheetName,
mcmcSettings, nominal, priors, doNotEstimate, log10params, ...). If sheetName
is empty every sheet is run (batch mode). Writes <sheet>_stats.csv and plots
to outputFolder.
"""
import os, sys, json
import numpy as np, pandas as pd
from baydiff.inversion import run, load_sheet, Problem
from baydiff import plots
import matplotlib.pyplot as plt

def main(path):
    inputs = json.load(open(path))
    base = os.path.dirname(os.path.abspath(path))
    data = inputs['dataFile'] if os.path.isabs(inputs['dataFile']) else os.path.join(base, inputs['dataFile'])
    out = inputs.get('outputFolder') or os.path.join(base, 'output')
    os.makedirs(out, exist_ok=True)
    sheets = [inputs['sheetName']] if inputs.get('sheetName') else pd.ExcelFile(data).sheet_names
    for sh in sheets:
        d = load_sheet(data, sh)
        print(f"===== Inverting Fo data from sample '{d['samplename']}' on sheet '{sh}' =====")
        r = run(inputs, d, seed=inputs.get('seed', 0))
        st = r['stats']
        print(f"Removed {r['pct_removed']:.2g}% low-probability samples; acceptance {r['acceptance']:.2f}")
        print(st.to_string())
        print(f"Estimated diffusion time: MAP = {st.loc['duration','MAP']:.4g} d; median = "
              f"{st.loc['duration','median']:.4g} d ({st.loc['duration','lower_95']:.4g}-{st.loc['duration','upper_95']:.4g} at 95%)")
        if inputs.get('writeStatsToDisk', True) or len(sheets) > 1:
            st.to_csv(os.path.join(out, f'{sh}_stats.csv'))
        if inputs.get('writePlotsToDisk', True) or inputs.get('plotResults', False):
            fig, ax = plt.subplots(figsize=(6, 4))
            plots.datafit(ax, r['problem'], r['m'], r['logP'])
            ax.set_xlabel('Distance from rim (µm)'); ax.set_ylabel('Fo'); ax.legend(frameon=False, fontsize=8)
            fig.tight_layout(); fig.savefig(os.path.join(out, f'{sh}_datafit.png'), dpi=150); plt.close(fig)
            ilog = r['problem'].log10[r['problem'].est]
            plots.chains(r['chain'], r['problem'].names_est, os.path.join(out, f'{sh}_chains.png'), ilog)
            plots.marginals(r['m'], r['problem'].names_est, os.path.join(out, f'{sh}_marginals.png'))

if __name__ == '__main__':
    main(sys.argv[1])
