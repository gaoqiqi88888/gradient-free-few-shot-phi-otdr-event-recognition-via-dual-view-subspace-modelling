"""Figure 7 redesign, retaining figures4papers-derived manuscript conventions.
Attribution: Chen Liu, figures4papers, CC BY-NC 4.0. No example data reused.
Panel b replaces overlapping accuracy/F1 scatter with separated method rows.
"""
from pathlib import Path
import json, hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

R=Path(__file__).resolve().parent
SOURCE=Path('C:/Users/rong/paper/luc_dino_reconstruction_20261201/reports/closed_raw.csv')
d=pd.read_csv(SOURCE);d=d[d.split=='test']
names=['1D-CNN','CNN-LSTM','MiniROCKET','SimpleShot-adapted','SubspaceAD-style','LUC-DINO']
colors=['#767676','#E9A6A1','#9A4D8E','#42949E','#B64342','#0F4D92']
marks=['s','^','D','v','P','o']
labels={n:n.replace('SimpleShot-adapted','SimpleShot adapted').replace('LUC-DINO','GF-DVS (Proposed)') for n in names}
plt.rcParams.update({'font.family':'Arial','font.size':10,'axes.labelsize':10,'axes.titlesize':11,'axes.linewidth':1.05,'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False,'svg.fonttype':'none','pdf.fonttype':42,'savefig.facecolor':'white'})
assert d.groupby(['method','K']).size().eq(20).all()
assert all(d[d.method==n].K.nunique()==3 for n in names)
summary=d.groupby(['method','K'])[['f1','accuracy']].agg(['mean','std'])
summary.to_csv(R/'plotted_summary.csv')
fig=plt.figure(figsize=(11.4,11.4*1535/4410))
a=fig.add_axes([.055,.16,.365,.68]);b=fig.add_axes([.66,.16,.32,.68])
for n,c,m in zip(names,colors,marks):
    g=summary.loc[n].loc[[1,4,16]]
    a.errorbar([0,1,2],g[('f1','mean')],yerr=g[('f1','std')],marker=m,color=c,capsize=2,lw=1.5,ms=4,label=labels[n])
a.set(xticks=[0,1,2],xticklabels=[1,4,16],xlabel='Labelled traces per class K',ylabel='Test macro-F1 (%)',ylim=(20,102))
a.legend(fontsize=8,loc='lower right',ncol=2,columnspacing=.6,handlelength=1.25)
a.set_title('(a) Matched support budgets',loc='left',y=1.12,fontweight='bold')
order=['LUC-DINO','SubspaceAD-style','SimpleShot-adapted','MiniROCKET','1D-CNN','CNN-LSTM']
b.axhspan(-.46,.46,facecolor='#EDF4FA',zorder=0)
for i,n in enumerate(order):
    c=colors[names.index(n)]
    b.axhline(i,color='#E8EBEF',lw=.7,zorder=0)
    for metric,offset,marker,filled in [('f1',-.14,'o',True),('accuracy',.14,'s',False)]:
        g=summary.loc[(n,16)]
        b.errorbar(g[(metric,'mean')],i+offset,xerr=g[(metric,'std')],fmt=marker,color=c,mfc=c if filled else 'white',mec=c,mew=1.2,ms=5.5,capsize=2.3,elinewidth=1.2,zorder=3)
b.set(yticks=range(6),yticklabels=[labels[n] for n in order],xlim=(65,100),xticks=np.arange(65,101,5),ylim=(5.55,-.6),xlabel='Test score (%)')
b.tick_params(axis='y',length=0,pad=10,labelsize=9)
b.spines['left'].set_visible(False)
b.set_axisbelow(True);b.grid(axis='x',color='#E8EBEF',lw=.7,ls=':')
b.set_title('(b) Performance at K = 16',loc='left',y=1.12,fontweight='bold')
for tick in b.get_yticklabels():
    if 'Proposed' in tick.get_text():tick.set_color('#0F4D92');tick.set_fontweight('bold')
handles=[Line2D([],[],marker='o',ls='none',color='#333333',ms=5.5,label='Macro-F1'),Line2D([],[],marker='s',ls='none',color='#333333',mfc='white',ms=5.5,label='Accuracy')]
b.legend(handles=handles,loc='lower left',bbox_to_anchor=(0,1.015),ncol=2,fontsize=9,handletextpad=.4,columnspacing=1.4,borderaxespad=0)
for ext in ['png','pdf','svg']:
    fig.savefig(R/f'Figure07.{ext}',dpi=450)
plt.close(fig)
(R/'plot_provenance.json').write_text(json.dumps({'source':str(SOURCE),'source_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),'n_per_method_and_K':20,'error_bars':'sample standard deviation, ddof=1','metrics_unchanged':True,'panel_a':'K=1,4,16 Macro-F1, original series retained','panel_b':'K=16, separated rows, filled circle Macro-F1, open square accuracy','source_license':'figures4papers CC BY-NC 4.0; same manuscript plotting conventions'},indent=2),encoding='utf-8')
print(summary.loc[('LUC-DINO',16)].to_string())
