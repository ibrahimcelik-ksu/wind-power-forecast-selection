"""Store editable axes, lines, markers and labels in a legacy MATLAB HG MAT-file."""
import itertools
from pathlib import Path
import numpy as np
from scipy.io import savemat,loadmat
from matplotlib.colors import to_rgb

def save_figure(fig,labels,keys,path):
    counter=itertools.count(1);fields=['type','handle','properties','children','special']
    empty=np.empty((0,0));dtype=np.dtype([(k,'O') for k in fields])
    def array(items):
        if not items:return empty
        a=np.empty((1,len(items)),dtype=dtype)
        for i,row in enumerate(items):a[0,i]=row
        return a
    def node(kind,props,children=None):
        return kind,float(next(counter)),props,array(children or []),empty
    def line(x,y,color,ls='-',mark='none',name=''):
        rgb=np.array(to_rgb(color))
        return node('line',dict(XData=np.asarray(x,dtype=float),YData=np.asarray(y,dtype=float),Color=rgb,
                    LineStyle=ls,Marker=mark,MarkerFaceColor=rgb,MarkerSize=3.5,LineWidth=1.1,DisplayName=name))
    def label(x,y,s,rotation=0,align='center'):
        return node('text',dict(Units='normalized',Position=[x,y,0.],String=s,FontSize=8.,
                    Rotation=float(rotation),HorizontalAlignment=align,VerticalAlignment='middle',Interpreter='none',Clipping='off'))
    def marker(m):return {'D':'diamond','s':'square','^':'^','o':'o','None':'none','none':'none','|':'none','_':'none','':'none'}.get(m,'none')
    fig.canvas.draw();renderer=fig.canvas.get_renderer();axes=[]
    for ax in fig.axes:
        children=[]
        for c in ax.collections:
            for seg in c.get_segments():
                if len(seg):children.append(line(seg[:,0],seg[:,1],c.get_colors()[0][:3]))
        for l in ax.lines:
            pts=ax.transData.inverted().transform(l.get_transform().transform(l.get_xydata()))
            mk=marker(l.get_marker());ls=l.get_linestyle()
            if ls in ['None','none','']:ls='none'
            if ls=='none' and mk=='none':continue
            children.append(line(pts[:,0],pts[:,1],l.get_color(),ls,mk))
        for obj,rot in [(ax.title,0),(ax.xaxis.label,0),(ax.yaxis.label,90)]:
            if obj.get_text():
                box=obj.get_window_extent(renderer);pt=ax.transAxes.inverted().transform([(box.x0+box.x1)/2,(box.y0+box.y1)/2])
                children.append(label(*pt,obj.get_text(),rot))
        props=dict(Units='normalized',Position=ax.get_position().bounds,XLim=ax.get_xlim(),YLim=ax.get_ylim(),
                   XTick=np.asarray(ax.get_xticks(),float),YTick=np.asarray(ax.get_yticks(),float),Box='off',FontSize=8.,NextPlot='add')
        for k,items in [('XTickLabel',ax.get_xticklabels()),('YTickLabel',ax.get_yticklabels())]:
            props[k]=np.array([t.get_text() for t in items],dtype=object) if items else ''
        axes.append(node('axes',props,children))
    leg=[];positions=fig.legends[0].get_texts()
    for s,l,t in zip(labels,keys,positions):
        box=t.get_window_extent(renderer);pt=fig.transFigure.inverted().transform([box.x0,(box.y0+box.y1)/2]);x,y=pt
        leg.extend([line([x-.044,x-.012],[y,y],l.get_color(),l.get_linestyle(),marker(l.get_marker())),label(x,y,s,align='left')])
    axes.append(node('axes',dict(Units='normalized',Position=[0.,0.,1.,1.],XLim=[0.,1.],YLim=[0.,1.],Visible='off'),leg))
    entry=node('figure',dict(Name=path.stem,NumberTitle='off',Units='pixels',Position=[50.,50.,900.,360.],Color=[1.,1.,1.],PaperPositionMode='auto'),axes)
    savemat(path,{'hgS_070000':array([entry])},do_compression=True,long_field_names=True)
    assert len(loadmat(path,simplify_cells=True)['hgS_070000']['children'])==len(fig.axes)+1
