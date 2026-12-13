"""Reduce the CC BY 4.0 Cubico archive to timestamped power and wind channels."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import tempfile
import urllib.request
from zipfile import ZipFile
import time
import pandas as pd

RECORDS={'Penmanshiel':'16807304','Kelmarsh':'16807551'}

def catalog(record):
    for retry in range(4):
        try:
            with urllib.request.urlopen('https://zenodo.org/api/records/'+record,timeout=45) as r:return json.load(r)['files']
        except OSError:
            if retry==3:raise
            time.sleep(2**retry)

def verified_file(entry, path):
    if path.exists() and path.stat().st_size==entry['size']:
        with path.open('rb') as fh:
            if hashlib.file_digest(fh,'md5').hexdigest()==entry['checksum'].split(':')[-1]:return
    for attempt in range(4):
        try:
            digest=hashlib.md5()
            with urllib.request.urlopen(entry['links']['self'],timeout=100) as response,path.open('wb') as out:
                while chunk:=response.read(1024*1024):out.write(chunk);digest.update(chunk)
            if digest.hexdigest()!=entry['checksum'].split(':')[-1]:raise OSError('Incomplete or mismatched '+entry['key'])
            return
        except OSError:
            if attempt==3:raise
            time.sleep(2**attempt)

def process(job):
    root,site,e,cache=job
    name=e['key'];folder=root/'reduced'/site
    folder.mkdir(parents=True,exist_ok=True)
    segmented = site=='Penmanshiel' and '_2023_' in name
    done=folder/(name+('.parts.ok' if segmented else '.ok'))
    if done.exists():return
    with tempfile.TemporaryDirectory(dir=root) as d:
        path=Path(d)/name
        if cache and (cache/name).exists():path=cache/name
        verified_file(e,path)
        with ZipFile(path) as z:
            members=[n for n in z.namelist() if re.search(rf'Turbine_Data_{site}_\d+_',n,re.I)]
            if not members:raise ValueError(name)
            for member in members:
                m=re.search(rf'Turbine_Data_{site}_(\d+)_',member,re.I)
                with z.open(member) as stream:
                    data=pd.read_csv(stream,skiprows=9,usecols=['# Date and time','Power (kW)','Wind speed (m/s)'])
                data.columns=['time' if col=='# Date and time' else 'P' if col=='Power (kW)' else 'W' for col in data.columns]
                data['time']=pd.to_datetime(data.time)+pd.Timedelta(minutes=10)
                data.set_index('time')[['P','W']].astype('float32').to_pickle(folder/(f'T{int(m[1]):02d}_'+re.search(r'SCADA_(\d{4})',name)[1]+(('_'+Path(name).stem.split('_')[-1]) if segmented else '')+'.pkl'))
        done.write_text(e['checksum'])
    print('Ready',site,name,flush=True)

def main(root,workers,cache):
    root.mkdir(parents=True,exist_ok=True)
    tasks=[]
    for site,record in RECORDS.items():
        files=catalog(record)
        for e in files:
            if re.search(rf'^{site}_SCADA_20\d\d.*\.zip$',e['key'],re.I):tasks.append((root,site,e,cache))
    tasks.sort(key=lambda x:(int(re.search('SCADA_(\\d{4})',x[2]['key'])[1]),x[1]))
    failures=[]
    with ThreadPoolExecutor(workers) as pool:
        pending=[(job,pool.submit(process,job)) for job in tasks]
        for job,result in pending:
            try:result.result()
            except Exception as ex:failures.append((job[2]['key'],repr(ex)));print('Failed',failures[-1],flush=True)
    if failures:raise RuntimeError(failures)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--workers',type=int,default=4);p.add_argument('--cache',type=Path)
    args=p.parse_args();main(args.root,args.workers,args.cache)
