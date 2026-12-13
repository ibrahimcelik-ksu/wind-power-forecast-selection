This folder contains the December-choice analysis of the source installation. Run from the extracted folder, using Python 3.12 with numpy, scipy, pandas, scikit-learn, openpyxl and threadpoolctl installed. The original operator workbook is required for the private portion. No operator raw readings are redistributed.

python prepare_local.py path/to/operator.xlsx
python validation/code/benchmark.py validation --units A15 A25 --jobs 2
python access_revision/field_final/rule.py
python lightgbm_source.py   (LightGBM rows of Table IV)

Public extension using the five machines from the Penmanshiel archive (Plumley and Takeuchi, Zenodo 16807304, CC BY 4.0):
python validation/code/download_public.py validation
python validation/code/prepare.py validation
python validation/code/benchmark.py validation --units T11 T12 T13 T14 T15 --jobs 2
python access_revision/field_final/external.py

val_low, val_mid and val_high are December GRU-minus-persistence MAE (kW). Negative values select the GRU. dMAE and dRMSE are winter rule-minus-reference errors. Bootstrap limits are paired and pointwise. The listed CSVs contain the completed analyses. The subgroup rule is an exploratory retrospective analysis.
