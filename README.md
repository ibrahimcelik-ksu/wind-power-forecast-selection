# Reproducibility package

İ. Çelik, "Evaluating Power-Curve-Based Rules for Using Machine-Learning Wind Power Forecasts Instead of Persistence: A Multi-Site Intra-Hour Study", submitted to IEEE Access.

The package contains the analysis code, preprocessing checks, model settings and derived aggregate results (daily error sums and summary tables). Raw operator records of the anonymous source installation are confidential and are not included. Public SCADA files are not redistributed. The preparation scripts rebuild the model inputs from the versioned public archives listed in docs/THIRD_PARTY_DATA.md.

## Folders

| Folder | Content | Language |
|---|---|---|
| python/ | Source installation, external three-family experiment, power-curve rule, equal-count controls, additional 2016 quarter, larger GRU, source Transformer | Python 3.12 |
| transformer_external/ | Supplementary Transformer at the three external farms (independent JAX implementation) and Figures 6–9 | Python |
| matlab/ | MATLAB re-implementation of the source models and checks against the archived results. The private workbook is expected as source_site_data.xlsx | MATLAB R2023b or later |

## Where each result of the paper comes from

| Paper items | Folder | Without raw data |
|---|---|---|
| Source installation: Tables II, IV, V, VI and IX, Figs. 2–5 | python/source_experiment (archived results in operator_scores.csv, tree.csv, validation/results and access_revision/field_final); Transformer rows in python/access_revision/transformer_source | archived results only, refit needs the private operator workbook |
| Model settings of Table III | python/validation/code (GRU, Ridge, LAD), python/source_experiment/lightgbm_source.py and python/access_revision/families/compare.py (LightGBM), python/access_revision/transformer_source/tf_check.py (Transformer) | |
| External fixed rule and model families: Tables VII and VIII, Figs. 6, 7 and 10 | python/access_revision/families and python/access_revision/multisite | python python/access_revision/families/analyze.py, python python/access_revision/families/gain_share.py (gain and share of gain in Table VII, Eqs. (20) and (21)), python python/access_revision/multisite/summarize.py |
| Power-curve rule and bandwidths: Table X, Fig. 8 | python/access_revision/curve_test | python python/access_revision/curve_test/analyze.py |
| Equal-count controls and 2016 quarter: Tables XI and XII, Fig. 9 | python/access_revision/frequency (with curve_test) | see python/FREQUENCY_CONTROL.txt |
| Larger GRU: Table XIII | python/access_revision/larger_gru | python python/access_revision/larger_gru/analyze_strong.py |
| External Transformer rows of Tables VII, VIII, X, XI and XII, Figs. 6–9 | transformer_external/model | python transformer_external/model/summary.py, python transformer_external/model/tables_tf.py |

Equation sources are listed in matlab/Denklem_kaynaklari.txt (Turkish) and in Section II of the paper. The error measures of Section II-D are the MAE and RMSE, Eqs. (17) and (18), the paired MAE difference, Eq. (19), the gain over persistence, Eq. (20), and the share of this gain, Eq. (21). The percentages in Tables XI and XIII use the same Eq. (21).

## Notes
- Further instructions: python/README.md (external experiment and public-data refit), python/MODEL_COMPARISON.md (model families), python/CURVE_EXPERIMENT.md (power-curve rule), python/FREQUENCY_CONTROL.txt (equal-count controls), python/source_experiment/README.txt (source installation), transformer_external/README.txt, matlab/OKU_BENI.txt (Turkish).
- Site codes A15 and A25 denote the 1.5 MW and 2.5 MW periods of the anonymous source installation.
- All errors are in kW. Negative differences favor the first-named forecast.
- Some scripts also write intermediate quantities that are not reported in the paper, such as a single validation choice per lead. Only the quantities listed above enter the paper.
- Pointwise intervals use paired circular seven-day block bootstrap with 2,000 replicates. Holm families are described in Sections II-F, II-H and II-I of the paper.
- Public data: C. Plumley and R. Takeuchi, Penmanshiel wind farm data v3, doi:10.5281/zenodo.16807304, and Kelmarsh wind farm data v4, doi:10.5281/zenodo.16807551; A. Clerc and E. Lingkan, Hill of Towie wind farm open dataset v2.0.0, doi:10.5281/zenodo.20204946 (CC BY 4.0).

## License
CC BY 4.0, see LICENSE.md.

## Integrity
MANIFEST_SHA256.txt lists the SHA-256 hash of every file.

## Version history
- 1.2.0: matches the revised manuscript. The GRU code contains only the GRU used in the paper (unused bidirectional LSTM and weather-input code removed, GRU outputs unchanged). Added gain_share.py for Eqs. (20) and (21). Equation numbers updated to the 26 equations of the paper.
- 1.1.0: larger-GRU robustness check, source-site Transformer statistics, LightGBM source script and the table of paper items.
