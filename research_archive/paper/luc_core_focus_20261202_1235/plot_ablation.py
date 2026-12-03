"""figures4papers conventions, Chen Liu, CC BY-NC 4.0; see archived licence.
New content: matched OTDR encoder/view factorial ablations from saved scores.
"""
from pathlib import Path
import shutil,hashlib,json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent;P=R.parent;F=P/'luc_ppt_figures_20261202_0736/figures'
B=F/'backup_before_core_focus_20261202_1235';B.mkdir(exist_ok=True)
for n in [8,9,10,11]:
    for ext in ['png','pdf','svg']:
        q=F/f'Figure{n:02d}.{ext}'
        if q.exists() and not (B/q.name).exists():shutil.copy2(q,B/q.name)
for old,new in [(10,1),(9,3),(11,4)]:
    for ext in ['png','pdf','svg']:shutil.copy2(B/f'Figure{old:02d}.{ext}',F/f'FigureS{new:02d}.{ext}')
plt.rcParams.update({'font.family':'Arial','font.size':10,'axes.labelsize':10,'axes.titlesize':11,'axes.linewidth':1.1,'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False,'svg.fonttype':'none','pdf.fonttype':42})
BLUE='#0F4D92';TEAL='#42949E';GRAY='#767676'
d=pd.read_csv(R/'reports/factorial_raw.csv');views=['STFT','Reshape','Equal','Weighted'];labels=['log-STFT','Reshape','Dual 1:1','Dual 2:1']
fig,axs=plt.subplots(1,3,figsize=(11,3.4))
for ax,k in zip(axs,[1,4,16]):
    for enc,dx,col,mk in [('Native',-.10,GRAY,'s'),('LUC',.10,BLUE,'o')]:
        z=d[(d.encoder==enc)&(d.K==k)].groupby('view').f1.agg(['mean','std']).loc[views]
        ax.errorbar(np.arange(4)+dx,z['mean'],yerr=z['std'],fmt=mk,color=col,capsize=3,ms=5,lw=1.2,label='Native DINOv3' if enc=='Native' else 'LUC-DINO')
    ax.set(xticks=range(4),xticklabels=labels,ylabel='Test macro-F1 (%)');ax.tick_params(axis='x',labelsize=8)
    ax.set_title(f'({chr(97+[1,4,16].index(k))}) K = {k}',loc='left',fontweight='bold')
    ax.set_ylim({1:(40,78),4:(70,91),16:(86,97)}[k])
axs[0].legend(fontsize=8,loc='lower right')
fig.tight_layout(pad=1.2)
for ext in ['png','pdf','svg']:fig.savefig(F/f'Figure08.{ext}',dpi=450,bbox_inches='tight',pad_inches=.06)
plt.close(fig)
q=pd.read_csv(P/'luc_dino_reconstruction_20261201/reports/mechanism_paired.csv');q=q[(q.split=='test')&(q.K==16)]
names=['native','random_mean','readout_only','opposite','norm_mean','fixed_shrink','energy_shrink','shuffle']
labs=['Native DINOv3','Random direction mean','Readout-only correction','Opposite correction','Per-layer L2 readout','Fixed update shrinkage','Energy-matched shrinkage','Shuffled correction']
fig,ax=plt.subplots(figsize=(7,3.5))
for i,n in enumerate(names):
    z=q[q.reference==n].iloc[0];col=BLUE if z.p_t_holm<.05 else GRAY
    ax.errorbar(z.gain,i,xerr=[[z.gain-z.ci_low],[z.ci_high-z.gain]],fmt='o',color=col,capsize=3,ms=5,lw=1.2)
ax.axvline(0,color=GRAY,ls='--',lw=.8);ax.set(yticks=range(8),yticklabels=labs,xlabel='Proposed minus control (F1 percentage points)');ax.invert_yaxis();fig.tight_layout()
for ext in ['png','pdf','svg']:fig.savefig(F/f'FigureS02.{ext}',dpi=450,bbox_inches='tight',pad_inches=.06)
plt.close(fig)
dest=F/'core_focus_sources_20261202';dest.mkdir(exist_ok=True)
for path in [Path(__file__),R/'analyse_factorial.py']:shutil.copy2(path,dest/path.name)
shutil.copy2(F/'results_sources_20261202/figures4papers_LICENSE.txt',dest/'figures4papers_LICENSE.txt')
files=[F/f'{name}.{ext}' for name in ['Figure08','FigureS01','FigureS02','FigureS03','FigureS04'] for ext in ['png','pdf','svg']]
(R/'figure_manifest.json').write_text(json.dumps([dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in files],indent=2),encoding='utf-8')
print('Main Figure08 and supplementary FiguresS01–S04 ready')
