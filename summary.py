from pathlib import Path
import numpy as np,pandas as pd
D=Path(__file__).resolve().parent;B=D.parent/'access_revision'
sites=['Penmanshiel','Kelmarsh','HillofTowie']
rows=[]
def add(i,s,m,p,x,val,lo=np.nan,hi=np.nan):rows.append((i,s,m,p,x,val,lo,hi))
def original():
    def data(filename):return pd.read_csv(B/filename).query('site in @sites')
    for r in data('families/scores.csv').query("policy=='fixed' and ref=='always'").itertuples():
        add(5,r.site,r.family,'fixed-continuous',r.lead,r.dMAE)
    for r in data('families/annual.csv').query("family=='GRU' and lead==60").itertuples():
        add(6,r.site,'GRU','fixed-continuous',r.year,r.fixed_minus_always)
        add(6,r.site,'GRU','fixed-persistence',r.year,r.fixed_minus_persistence)
    for r in data('curve_test/scores.csv').query("ref=='always' and lead==60").itertuples():
        if r.rule in ['c0595','c1090','c2080']:add(7,r.site,r.family,r.rule,60,r.dMAE,r.lo,r.hi)
    for panel,name in [('annual','matched'),('quarter','q4_results')]:
        for r in data(f'frequency/{name}.csv').query("reference=='exact' and lead==60").itertuples():
            add(8,r.site,r.model,panel,60,r.delta_kW,r.lower95,r.upper95)
def aggregate(site,years,quarter,checks):
    pairs=[('fixed','model'),('fixed','persist'),('c0595','model'),('c1090','model'),('c2080','model'),('c1090','equal')]
    rng=np.random.default_rng(76431);N=0;bn=np.zeros(2000);S=np.zeros((6,6));boot=np.zeros((2000,6,6))
    for year in years:
        fn=f'{site}_{year}.npz';z=np.load(D/'daily'/fn)
        ref=np.load(B/'frequency'/('q4' if quarter else 'daily')/fn)
        np.testing.assert_array_equal(z['n'],ref['n']);np.testing.assert_array_equal(z['k'],ref['active'])
        if not quarter:np.testing.assert_allclose(z['persist'],np.load(B/'curve_test/daily'/fn)['Persist'][:,:,0],rtol=3e-6,atol=.12)
        checks.append((site,year,z['n'].sum(),int(z['k'].sum()),*z['epochs']))
        ix=np.flatnonzero(z['n']);sl=slice(ix.min(),ix.max()+1);n=z['n'][sl];L=len(n)
        dif=np.stack([(z[a]-z[b])[sl] for a,b in pairs],axis=1)
        starts=rng.integers(L,size=(2000,(L+6)//7));idx=((starts[:,:,None]+np.arange(7))%L).reshape(2000,-1)[:,:L]
        w=np.zeros((2000,L));np.add.at(w,(np.arange(2000)[:,None],idx),1)
        N+=n.sum();bn+=w@n;S+=dif.sum(0);boot+=(w@dif.reshape(L,-1)).reshape(boot.shape)
        if not quarter:
            for i,k in enumerate(['fixed-continuous','fixed-persistence']):add(6,site,'Transformer',k,year,dif[:,i,5].sum()/n.sum())
    est=S/N;lo,hi=np.quantile(boot/bn[:,None,None],[.025,.975],axis=0)
    if not quarter:
        for i,v in enumerate(est[0]):add(5,site,'Transformer','fixed-continuous',10*(i+1),v)
        for i,rule in enumerate(['c0595','c1090','c2080'],start=2):add(7,site,'Transformer',rule,60,est[i,5],lo[i,5],hi[i,5])
    add(8,site,'Transformer','quarter' if quarter else 'annual',60,est[5,5],lo[5,5],hi[5,5])
    return N
if __name__=='__main__':
    original();annual=quarter=0;checks=[]
    for site in sites:
        annual+=aggregate(site,range(2017,2027 if site=='HillofTowie' else 2025),False,checks)
        quarter+=aggregate(site,[2016],True,checks)
    assert annual==1484874 and quarter==44024
    df=pd.DataFrame(rows,columns='figure farm model policy x delta_kW lo95 hi95'.split())
    assert not df.duplicated(['figure','farm','model','policy','x']).any() and len(df)==233
    df.to_csv(D/'figure_data.csv',index=False)
    pd.DataFrame(checks,columns='farm year n k epoch17 epoch41 epoch73'.split()).to_csv(D/'sample_checks.csv',index=False)
