from pathlib import Path
import pandas as pd,numpy as np
from editable_figure import save_figure
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
D=Path(__file__).resolve().parent;data=pd.read_csv(D/'figure_data.csv')
farms=['Penmanshiel','Kelmarsh','HillofTowie'];models=['Linear','LightGBM','GRU','Transformer']
colors=['#155675','#b45120','#557148','#824887'];marks=['o','s','^','D'];styles=['-','--','-.',':']
plt.rcParams.update({'font.size':8,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
def intervals(ax,r,y,i):
    ax.errorbar(r.delta_kW,y,xerr=[[r.delta_kW-r.lo95],[r.hi95-r.delta_kW]],fmt=marks[i],ms=3.5,color=colors[i],elinewidth=1,capsize=2)
for num in [6,7,8,9]:
    df=data[data.figure==num];fig,axes=plt.subplots(1,2 if num==9 else 3,figsize=(7.5,2.8 if num==8 else 3.0),sharey=True)
    labels=models
    for j,ax in enumerate(axes):
        farm=farms[j];g=df[df.farm==farm]
        ax.set_title(farm.replace('HillofTowie','Hill of Towie'),fontsize=9)
        if num in [6,7]:
            seq=[(m,'fixed-continuous') for m in models] if num==6 else [(m,p) for m in ['GRU','Transformer'] for p in ['fixed-persistence','fixed-continuous']]
            ax.axhline(0,c='.45',lw=.7);ax.grid(axis='y',alpha=.15)
            labels=[]
            for i,(m,p) in enumerate(seq):
                v=g[(g.model==m)&(g.policy==p)].sort_values('x')
                ax.plot(v.x,v.delta_kW,c=colors[i],marker=marks[i],ls=styles[i],ms=3.5,lw=1.35)
                labels.append(m if num==6 else m+(' vs persistence' if p=='fixed-persistence' else ' vs continuous'))
            ax.set_xlabel('Forecast lead (min)' if num==6 else 'Test year')
            ax.set_xticks(range(10,61,10) if num==6 else range(2018,2027 if j==2 else 2025,3))
            if j==0:ax.set_ylabel('Fixed rule minus reference MAE (kW)')
        else:
            ax.axvline(0,c='.5',lw=.7)
            if num==8:
                labels=['5–95%','10–90%','20–80%']
                for i,p in enumerate(['c0595','c1090','c2080']):
                    for k,m in enumerate(models):intervals(ax,g[(g.policy==p)&(g.model==m)].iloc[0],3-k+.18*(1-i),i)
                ax.set_yticks([3,2,1,0],models);ax.set_ylim(-.6,3.6);ax.set_xlabel('Curve − continuous MAE (kW)')
            else:
                p=['annual','quarter'][j];ax.set_title(['Annual folds · farm-day matching','2016 Q4 · turbine-day matching'][j],fontsize=9)
                for i,m in enumerate(models):
                    for k,s in enumerate(farms):
                        v=df[(df.farm==s)&(df.model==m)&(df.policy==p)]
                        if len(v):intervals(ax,v.iloc[0],2-k+.16*(1.5-i),i)
                ax.set_yticks([2,1,0],[s.replace('HillofTowie','Hill of Towie') for s in farms]);ax.set_ylim(-.55,2.55);ax.set_xlabel('Curve − equal-count MAE (kW)')
    keys=[Line2D([],[],c=colors[i],marker=marks[i],ms=3.5,ls=styles[i] if num<8 else '-') for i in range(len(labels))]
    fig.legend(keys,labels,loc='upper center',frameon=False,ncol=len(labels),fontsize=7.3)
    fig.tight_layout(rect=[0,0,1,.9],w_pad=.7);fig.savefig(D/f'Fig{num}.png',dpi=600);save_figure(fig,labels,keys,D/f'Fig{num}.fig');plt.close(fig)
