Transformer encoder at the source installation (paper Section II-C, Table IV, Table IX last row, Section III-G)
tf_check.py trains the single-layer encoder (PyTorch) on the two operator periods with the same origins, splits,
seeds (17, 41, 73), learning rate (0.002), batch size (192), ten epochs and December checkpoint selection as the source GRU.
It needs the private operator records (operator_records_10min.csv), which are not distributed.
tf_final.py computes the reported statistics from its output (tf_res.pkl).
tf_final.json contains these statistics, so the reported Transformer numbers can be checked without the private records.
