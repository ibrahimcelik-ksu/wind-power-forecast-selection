"""Gain over persistence, Eq. (20), and share of the gain, Eq. (21), for the one-hour rows of Table VII.

Reads scores.csv written by analyze.py and writes gain_share_table_VII.csv.
Gain = MAE(persistence) - MAE(continuous use).  Share = 100 * dMAE(fixed rule vs continuous use) / gain.
"""
from pathlib import Path
import pandas as pd

D = Path(__file__).resolve().parent
d = pd.read_csv(D / 'scores.csv')
d = d[(d.lead == 60) & ~d.site.isin(['A15', 'A25'])]
rows = []
for (site, family), g in d.groupby(['site', 'family'], sort=False):
    g = g.set_index(['policy', 'ref'])['dMAE']
    vs_p, vs_c = g[('fixed', 'persist')], g[('fixed', 'always')]
    gain = -g[('always', 'persist')]
    rows.append([site, family, round(vs_p, 2), round(vs_c, 2), round(gain, 2), round(100 * vs_c / gain)])
out = pd.DataFrame(rows, columns=['site', 'family', 'fixed_vs_persistence', 'fixed_vs_continuous', 'gain_over_persistence', 'share_of_gain_pct'])
out.to_csv(D / 'gain_share_table_VII.csv', index=False)
print(out.to_string(index=False))
