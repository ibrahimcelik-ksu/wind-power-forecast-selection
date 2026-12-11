from pathlib import Path
import csv, io, zipfile
import numpy as np

root = Path(__file__).resolve().parent
required = [
    root/'derived_data/source_site/gru_loss_scores.csv',
    root/'derived_data/source_site/archived_expected_bilstm_60min.csv',
    root/'derived_data/summary_csv/operator_scores.csv',
    root/'derived_data/summary_csv/tree.csv',
    root/'derived_data/summary_csv/q4_results.csv',
    root/'derived_data/external_transformer_summaries/sample_checks.csv',
    root/'derived_data/daily_archives/external_transformer_daily_npz.zip',
    root/'derived_data/daily_archives/external_model_daily_mat.zip',
]
missing = [str(p.relative_to(root)) for p in required if not p.exists()]
if missing:
    raise SystemExit('Missing required files: ' + ', '.join(missing))

with open(root/'derived_data/external_transformer_summaries/sample_checks.csv', newline='', encoding='utf-8-sig') as f:
    rows = list(csv.DictReader(f))
print('Transformer sample-check rows:', len(rows))
try:
    n_total = sum(int(float(r['n'])) for r in rows if int(float(r['year'])) != 2016)
    n_q4 = sum(int(float(r['n'])) for r in rows if int(float(r['year'])) == 2016)
    print('Annual matched origins:', n_total)
    print('Q4 2016 origins:', n_q4)
except Exception as e:
    print('Sample-check aggregate note:', e)

archive = root/'derived_data/daily_archives/external_transformer_daily_npz.zip'
member = 'model/Penmanshiel_2017.npz'
with zipfile.ZipFile(archive) as zf:
    with zf.open(member) as fh:
        z = np.load(io.BytesIO(fh.read()))
        print('Penmanshiel 2017 keys:', z.files)
        print('Penmanshiel 2017 total origins:', int(z['n'].sum()))

print('Release structure check: OK')
