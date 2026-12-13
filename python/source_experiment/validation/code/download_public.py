"""Download the Penmanshiel v3 turbine group and verify the Zenodo digests."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import time
import urllib.request

FILES = ['Penmanshiel_SCADA_2017_WT11-15_3115.zip','Penmanshiel_SCADA_2018_WT11-15_3116.zip']

def download(root):
    dest=root/'data'
    dest.mkdir(parents=True,exist_ok=True)
    catalog='https://zenodo.org/api/records/16807304'
    for attempt in range(3):
        try:
            with urllib.request.urlopen(catalog,timeout=60) as response:
                records={f['key']:f for f in json.load(response)['files']}
            break
        except OSError:
            if attempt==2:raise
            time.sleep(1)
    def obtain(name):
        record=records[name]; path=dest/name
        for attempt in range(3):
            tmp=dest/(name+'.part')
            try:
                if not path.exists():
                    with urllib.request.urlopen(record['links']['self'],timeout=120) as response,tmp.open('wb') as file:
                        shutil.copyfileobj(response,file,1024*512)
                    check=tmp
                else:check=path
                with check.open('rb') as file: digest=hashlib.file_digest(file,'md5').hexdigest()
                if check.stat().st_size!=record['size'] or digest!=record['checksum'].split(':')[-1]:
                    raise ValueError('Archive failed verification: '+name)
                if check==tmp:tmp.replace(path)
                print(name,digest,flush=True);return(name,digest)
            except OSError:
                if attempt==2:raise
                time.sleep(2)
    with ThreadPoolExecutor(2) as pool: checks=dict(pool.map(obtain,FILES))
    (dest/'checksums.json').write_text(json.dumps(checks,indent=2))
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path);download(parser.parse_args().root)
