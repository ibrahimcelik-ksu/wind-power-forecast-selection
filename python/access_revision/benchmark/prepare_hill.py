"""Read monthly turbine power and wind tables from the versioned Hill of Towie ZIPs."""
import argparse,io
from pathlib import Path
from zipfile import ZipFile
from concurrent.futures import ThreadPoolExecutor
import re,time,urllib.request
import pandas as pd
from prepare_cubico import catalog

class RangeReader(io.RawIOBase):
    def __init__(self,entry):
        self.url=entry['links']['self'];self.size=entry['size'];self.position=0
        self.buffer=b'';self.start=0
    def readable(self):return True
    def seekable(self):return True
    def tell(self):return self.position
    def seek(self,offset,whence=0):
        self.position=max(0,offset+(self.position if whence==1 else self.size if whence==2 else 0));return self.position
    def read(self,size=-1):
        n=min(self.size-self.position,size if size>=0 else self.size)
        if n<=0:return b''
        if not(self.start<=self.position and self.position+n<=self.start+len(self.buffer)):
            start=self.position;end=min(self.size,start+max(n,8*1024*1024))-1
            for attempt in range(5):
                try:
                    url=self.url+'?download=1&offset='+str(start)+'&end='+str(end)
                    q=urllib.request.Request(url,headers={'Range':f'bytes={start}-{end}'})
                    with urllib.request.urlopen(q,timeout=70) as resp:
                        if resp.status!=206 or resp.getheader('Content-Range','').split('/')[0]!=f'bytes {start}-{end}':raise OSError('Byte range rejected')
                        body=resp.read()
                    if len(body)!=end-start+1:raise OSError('Partial range')
                    self.start,self.buffer=start,body;break
                except OSError:
                    if attempt==4:raise
                    time.sleep(2**attempt)
        offset=self.position-self.start;self.position+=n;return self.buffer[offset:offset+n]

def process(job):
    root,entry=job;year=entry['key'][:4];dest=root/'reduced'/'HillofTowie';dest.mkdir(exist_ok=True,parents=True)
    done=dest/(year+'.ok')
    if done.exists():return
    source=RangeReader(entry); pieces=[];power='wtc_ActPower_mean';wind='wtc_AcWindSp_mean'
    with ZipFile(source) as archive:
        members=sorted(n for n in archive.namelist() if re.search(r'tblSCTurbine_\d{4}_\d+\.csv$',n,re.I))
        if not members:raise ValueError(archive.namelist()[:10])
        for name in members:
            with archive.open(name) as f: columns=pd.read_csv(f,nrows=0).columns.to_list()
            timecol=next(k for k in columns if k.lower() in ['time','datetime','timestamputc','timestamp','periodend','timestamp_end','timeutc'])
            idcol=next(k for k in columns if k.lower() in ['stationnr','stationid'])
            fields=[timecol,idcol,wind]+([power] if power in columns else [])
            with archive.open(name) as f:d=pd.read_csv(f,usecols=fields)
            if power not in d:
                grid=next(n for n in archive.namelist() if n.lower()==name.lower().replace('tblscturbine','tblscturgrid'))
                with archive.open(grid) as f:g=pd.read_csv(f,usecols=[timecol,idcol,power])
                d=d.merge(g,on=[timecol,idcol],how='inner',validate='one_to_one')
            d=d.rename(columns={timecol:'time',idcol:'id',power:'P',wind:'W'})
            d['time']=pd.to_datetime(d.time,format='mixed',utc=True).dt.tz_localize(None)
            pieces.append(d)
    data=pd.concat(pieces,ignore_index=True)
    for index,grp in data.groupby('id'):
        unit=int(index)-2304509
        if not 1<=unit<=21:raise ValueError(index)
        grp.set_index('time')[['P','W']].astype('float32').sort_index().to_pickle(dest/f'T{unit:02d}_{year}.pkl')
    done.write_text(entry['checksum']+'; archived members checked by ZIP CRC32')
    print('Ready HillofTowie',year,len(data),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--workers',type=int,default=3);p.add_argument('--inspect',action='store_true');a=p.parse_args()
    entries=sorted((e for e in catalog('20204946') if re.fullmatch(r'20\d\d.zip',e['key'])),key=lambda e:e['key'])
    if a.inspect:
        with ZipFile(RangeReader(entries[2])) as z:
            n=next(n for n in z.namelist() if re.search('tblSCTurbine_',n,re.I));print(n,z.open(n).readline()[:5500]);print(z.namelist()[:10])
    else:
        with ThreadPoolExecutor(a.workers) as pool:list(pool.map(process,[(a.root,e) for e in entries]))
