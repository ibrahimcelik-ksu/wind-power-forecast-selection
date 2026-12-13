External Transformer experiment and Figures 6–9
==============================================
The figure series use the original three farms, test years, quarterly holdouts, eligible histories and forecast origins. The older three-family experiment remains the primary multiplicity-adjusted analysis. The additional Transformer intervals are exploratory pointwise intervals.

Replotting in MATLAB
Open model/ and call figures_matlab. It writes editable FIG, 600-dpi PNG and vector PDF files. The embedded manuscript images were rendered from figure_data.csv by plots.py. The included FIG files use the legacy MATLAB graphics-object representation, and their serialized axes were checked. They were not opened in MATLAB here. Running figures_matlab produces MATLAB-native savefig files from the same numerical values.

Independent numerical reproduction
sample_checks.csv lists every fold's origin count n, admissions k and selected epoch for each of seeds 17, 41 and 73. The NPZ file for each fold stores its daily n and k and arrays of error sums in kW over six leads (10 through 60 min). For the annual folds row 0 corresponds to January 1; for the 2016 Q4 folds it corresponds to October 1. persist is persistence; model is continuous Transformer; fixed is the 5–11 m/s rule; c0595, c1090 and c2080 are three operating-curve rules; equal is the exact expected error of random placement at the c1090 use count. Annual counts match within each farm-day; Q4 counts match within each turbine-day. The archived primary-model CSVs provide the original plotted data. Baseline NPZ files have been trimmed to the fields needed for sample and persistence checks.

From the extracted project root:
  python model/summary.py
  python model/plots.py
The first command validates 1,484,874 matched origins per annual lead and 44,024 additional quarterly origins. The numerical summaries and graphics can be recreated without raw data.

To refit, extract the companion Transformer_SCADA_Inputs.zip in the project root, so that access_revision/run/reduced/ contains the per-turbine records. Alternatively run:
  python access_revision/benchmark/prepare_cubico.py access_revision/run
  python access_revision/benchmark/prepare_hill.py access_revision/run
Then execute, for example:
  python model/run.py Penmanshiel 2017
Repeat for Penmanshiel and Kelmarsh for years 2016 through 2024 and HillofTowie for 2016 through 2026. The 2016 argument selects the Q4 check. Other years use the preceding training year. The new code reuses the existing sample-selection and operating-curve definitions. It checks n and k against the primary experiment for every day and annual persistence loss sums at all six horizons. The external encoder is an independent JAX implementation of the source architecture described in the paper. No trained source-site parameters were transferred.

Python dependencies recorded below.
jax==0.5.3
jaxlib==0.5.3
numpy==2.3.5
pandas==2.2.3
scipy==1.17.0
scikit-learn==1.8.0
matplotlib==3.10.8
