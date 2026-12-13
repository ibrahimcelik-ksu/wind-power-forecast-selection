"""Create regular turbine series and optional private monthly coverage counts."""
import argparse
from pathlib import Path
from zipfile import ZipFile
import pandas as pd
import numpy as np
from transfer_study import read_turbine,examples,CASES,NEW_START

def public(root):
    for unit in range(11,16):
        frames=[];logs=[]
        for year in [2017,2018]:
            archive,=(root/'data').glob(f'Penmanshiel_SCADA_{year}_WT11-15*.zip')
            with ZipFile(archive) as z:
                source,=[s for s in z.namelist() if s.startswith(f'Turbine_Data_Penmanshiel_{unit}_')]
                status,=[s for s in z.namelist() if s.startswith(f'Status_Penmanshiel_{unit}_')]
                with z.open(source) as file:
                    frame=pd.read_csv(file,skiprows=9,usecols=['# Date and time','Power (kW)','Wind speed (m/s)'])
                frame=frame.rename(columns={'# Date and time':'time','Power (kW)':'P','Wind speed (m/s)':'W'}).set_index('time')
                frame.index=pd.to_datetime(frame.index)+pd.Timedelta(minutes=10)
                frames.append(frame)
                with z.open(status) as file:
                    logs.append(pd.read_csv(file,comment='#',usecols=['Timestamp start','Timestamp end','Status']))
        frame=pd.concat(frames).sort_index()
        assert frame.index.is_unique
        frame=frame.asfreq('10min').loc['2017-04-17':'2018-03-31'].copy()
        records=pd.concat(logs).drop_duplicates().query("Status=='Stop'")
        delta=np.zeros(len(frame)+1,int)
        start=frame.index.searchsorted(pd.to_datetime(records['Timestamp start']),side='right')
        end=frame.index.searchsorted(pd.to_datetime(records['Timestamp end'])+pd.Timedelta(minutes=10),side='left')
        valid=end>start
        np.add.at(delta,start[valid],1);np.add.at(delta,end[valid],-1)
        frame['stop']=np.cumsum(delta[:-1])>0
        frame.to_pickle(root/'data'/f'T{unit}.pkl')
        print('Prepared T'+str(unit),flush=True)

def private(root,book,archive):
    d=read_turbine(book)
    for name,year in [('A15',2016),('A25',2017)]:
        d.loc[f'{year}-04-17':f'{year+1}-03-31',['P','W']].to_pickle(root/'data'/f'{name}.pkl')
    new=d.loc[NEW_START:];_,_,eligible=examples(new,1)
    with ZipFile(archive) as z:
        sc=pd.read_csv(z.open('results/transfer_scores.csv'));tally=pd.read_csv(z.open('results/sample_counts.csv')).set_index('case')
    rows=[]
    for month,(start,end,first,last) in CASES.items():
        if month.startswith('initial'):continue
        tr=eligible&(new.index>=start)&(new.index+pd.Timedelta(hours=1)<end)
        te=eligible&(new.index>=first)&(new.index+pd.Timedelta(hours=1)<last)
        assert tr.sum()==tally.loc[month,'train_origins'] and te.sum()==tally.loc[month,'test_origins']
        bands=np.digitize(new.W.to_numpy(),[5.,11.])
        s=sc.query("horizon_min==60 and wind_bin_ms=='all' and case==@month").set_index('method')
        rows.append([month,*np.bincount(bands[tr],minlength=3),*np.bincount(bands[te],minlength=3),s.loc['Target only','rmse_kw']-s.loc['Scaled all','rmse_kw']])
    pd.DataFrame(rows,columns=['month','train_low','train_mid','train_high','test_low','test_mid','test_high','gain_kw']).to_csv(root/'results'/'coverage.csv',index=False)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path);parser.add_argument('--private-xlsx',type=Path)
    parser.add_argument('--archive',type=Path);parser.add_argument('--private-only',action='store_true')
    args=parser.parse_args()
    for sub in ['data','cache','results']:(args.root/sub).mkdir(parents=True,exist_ok=True)
    if args.private_xlsx:
        if not args.archive:parser.error('--archive is required with --private-xlsx')
        private(args.root,args.private_xlsx,args.archive)
    if not args.private_only:public(args.root)
