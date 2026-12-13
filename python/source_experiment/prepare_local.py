import sys
from pathlib import Path
sys.path.insert(0, 'validation/code')
from transfer_study import read_turbine
d=read_turbine(sys.argv[1])
out=Path('validation/data')
out.mkdir(parents=True, exist_ok=True)
for u,y in [('A15',2016),('A25',2017)]:
    d.loc[f'{y}-04-17':f'{y+1}-03-31',['P','W']].to_pickle(out/(u+'.pkl'))
