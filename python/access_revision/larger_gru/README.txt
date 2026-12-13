Larger-GRU robustness check (paper Section III-F and Table XIII)
PROTOCOL.md was written before any result of the larger model was computed.
Settings that differ from the external GRU: 32 hidden units, up to 20 epochs, at most 12,288 training histories per site-year.
Reproduce Table XIII from the included daily error sums (numpy, pandas, scipy):
    python access_revision/larger_gru/analyze_strong.py
This rewrites scores.csv and epochs.csv. scores.csv rows: S_* = larger GRU, G8_* = original eight-unit GRU,
fixed = 5-11 m/s rule, c1090 = 10-90% power-curve rule, always = continuous use, equal = equal-count expectation.
p_holm is the six-test Holm family (two rules x three farms) of the paper. epochs.csv lists the selected epoch of each seed.
To refit (needs the public SCADA inputs prepared under access_revision/run, see README.md):
    python access_revision/larger_gru/run_strong.py
