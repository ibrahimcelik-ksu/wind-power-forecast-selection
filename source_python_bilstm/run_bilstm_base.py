from pathlib import Path
import sys
import pandas as pd
import recurrent_check as rc

EXPECTED = {
    1500: {'mae_kw':191.836965438098, 'rmse_kw':278.0014891265359},
    2500: {'mae_kw':222.66476178735007, 'rmse_kw':337.39513741533773},
}

def main():
    if len(sys.argv) < 2:
        print('Usage: python run_bilstm_base.py "source_site_data.xlsx" [results_dir]')
        raise SystemExit(2)
    workbook=Path(sys.argv[1]).resolve()
    outdir=Path(sys.argv[2] if len(sys.argv)>2 else 'results_bilstm').resolve()
    outdir.mkdir(parents=True,exist_ok=True)
    if not workbook.exists():
        raise FileNotFoundError(workbook)
    rc.check_gradient('BiLSTM')
    d=rc.read_turbine(workbook)
    met=pd.read_excel(workbook,usecols=['TIME','Amb AirTemp Outside (avg )','Amb AirPress (avg )'])
    met=met.rename(columns={'TIME':'time','Amb AirTemp Outside (avg )':'temp','Amb AirPress (avg )':'press'}).set_index('time')
    if not isinstance(met.index,pd.DatetimeIndex):
        met.index=pd.to_datetime(met.index,unit='D',origin='1899-12-30').round('min')
    cache=outdir/'rnn_input.pkl'
    d.join(met.apply(pd.to_numeric,errors='coerce')).to_pickle(cache)
    frames=[]
    try:
        for year in (2016,2017):
            frames.append(rc.run((year,'BiLSTM','Base',cache,outdir)))
    finally:
        cache.unlink(missing_ok=True)
    scores=pd.concat(frames,ignore_index=True)
    scores.to_csv(outdir/'bilstm_base_scores.csv',index=False)
    rows=scores.query("horizon_min==60 and wind_bin_ms=='all'").copy()
    print('\n60-min BiLSTM Base results')
    print(rows[['capacity_kw','n_train','n_valid','n_test','epoch_17','epoch_41','epoch_73','mae_kw','rmse_kw']].to_string(index=False))
    print('\nComparison with archived manuscript values')
    ok=True
    for r in rows.itertuples():
        e=EXPECTED[int(r.capacity_kw)]
        dmae=float(r.mae_kw)-e['mae_kw']; drmse=float(r.rmse_kw)-e['rmse_kw']
        print(f"{int(r.capacity_kw)} kW: dMAE={dmae:+.9f} kW, dRMSE={drmse:+.9f} kW")
        ok &= abs(dmae)<1e-6 and abs(drmse)<1e-6
    print('EXACT_MATCH' if ok else 'NUMERIC_DIFFERENCE')

if __name__=='__main__':
    main()
