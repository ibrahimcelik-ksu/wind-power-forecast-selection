# Wind-power forecasting reproducibility package

This repository accompanies the manuscript:

**Evaluating Power-Curve-Based Rules for Using Machine-Learning Wind Power Forecasts Instead of Persistence: A Multi-Site Intra-Hour Study**

Author: Ibrahim Celik, Kahramanmaras Sutcu Imam University.

## What is included

- `code/source_matlab/`: verified MATLAB implementation of the source-site preprocessing, persistence, Ridge, LAD, LightGBM bridge, GRU/BiLSTM/Transformer routines, operating-curve thresholds and manuscript-result checks.
- `code/source_python_gru/`: retained NumPy GRU loss-function experiment code.
- `code/source_python_bilstm/`: retained Python BiLSTM comparison code.
- `code/external_transformer/`: JAX Transformer encoder, fold runner, summary/plot code and public-data preparation scripts.
- `derived_data/source_site/`: archived source-site neural-network result summaries.
- `derived_data/summary_csv/`: manuscript-level aggregate score tables.
- `derived_data/external_transformer_summaries/`: fold checks and summary tables used for figures and manuscript calculations.
- `derived_data/daily_archives/external_model_daily_mat.zip`: daily error-sum archives for the primary external model families. These are derived aggregates, not raw SCADA.
- `derived_data/daily_archives/external_transformer_daily_npz.zip`: daily Transformer error sums/counts for annual and Q4 experiments.

The two daily-error archives are kept as ZIP files only to stay below GitHub's browser-upload file-count limit. They can be downloaded and extracted without conversion.

## What is not included

The confidential source-site operator SCADA workbook is **not** redistributed. Public raw SCADA files for Penmanshiel, Kelmarsh and Hill of Towie are also not duplicated here; use the DOI links in `docs/THIRD_PARTY_DATA.md`.

To protect source-site confidentiality, the public code refers to the private workbook generically as `source_site_data.xlsx`.

## Quick checks without raw SCADA

Install NumPy and run:

```bash
python verify_release.py
```

The script checks the principal summary tables and opens one archived Transformer daily file directly from the ZIP archive.

## Source-site code

The MATLAB routines expect the confidential operator workbook to be supplied locally as `source_site_data.xlsx` or selected interactively. The workbook itself is not part of this public package. The archived derived outputs allow reviewers to audit reported score aggregation without access to the confidential raw records.

The retained NumPy GRU and BiLSTM code can be rerun when the private source workbook is available. Stochastic neural-network retraining can show small environment-dependent numerical differences; the archived score files are retained alongside the training code.

## External Transformer environment

Recorded environment:

```text
jax==0.5.3
jaxlib==0.5.3
numpy==2.3.5
pandas==2.2.3
scipy==1.17.0
scikit-learn==1.8.0
matplotlib==3.10.8
```

## Data availability wording

Ready-to-paste English and Turkish statements are in `docs/DATA_AVAILABILITY_EN.txt` and `docs/DATA_AVAILABILITY_TR.txt`. Replace the repository placeholder with the final GitHub URL or Zenodo DOI before manuscript submission.

## Integrity

`MANIFEST_SHA256.txt` records SHA-256 hashes of every file in this release.

## License

See `LICENSE_NOTE.md`. No license has been selected automatically.
