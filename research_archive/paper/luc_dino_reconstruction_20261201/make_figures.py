from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
R=Path(__file__).resolve().parent;M=R.parent/'dinov3_update_mechanism_20261201'
plt.rcParams.update({'font.family':'Arial','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.labelsize':10,'pdf.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white'})
BLUE='#4477AA';GREEN='#228833';PURPLE='#AA3377';RED='#EE6677';GRAY='#777777'
def save(fig,n):
    for ext in ['png','pdf','svg']:fig.savefig(R/'figures'/f'figure{n:02d}.{ext}',dpi=330,bbox_inches='tight',pad_inches=.08)
    plt.close(fig)
def box(ax,x,y,w,h,s,color=BLUE,fs=10):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.02,rounding_size=.07',lw=1.2,ec=color,fc='white'))
    ax.text(x+w/2,y+h/2,s,ha='center',va='center',fontsize=fs,color='#222222')
def arrow(ax,a,b,color=GRAY,style='-'):
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=11,lw=1,color=color,linestyle=style))
def schema():
    fig,ax=plt.subplots(figsize=(8.2,3.0));ax.set(xlim=(0,12),ylim=(0,4));ax.axis('off')
    ax.text(.05,3.7,'(a) Fit class statistics from labelled supports',weight='bold')
    ax.text(.05,1.8,'(b) Classify a query with fixed support states',weight='bold')
    for y,lab in [(2.55,'6K labelled\ntraces'),(.55,'Query\ntrace')]:
        box(ax,.1,y,1.3,.7,lab);box(ax,1.95,y,1.75,.7,'log-STFT\n+ reshape')
        box(ax,4.3,y,2.4,.7,'Shared LUC-DINO\nfrozen weights',GREEN)
        arrow(ax,(1.4,y+.35),(1.95,y+.35));arrow(ax,(3.7,y+.35),(4.3,y+.35))
    box(ax,7.3,2.55,1.85,.7,'Class PCA\nper view',PURPLE);box(ax,9.8,2.55,1.85,.7,'Means + bases',PURPLE)
    arrow(ax,(6.7,2.9),(7.3,2.9));arrow(ax,(9.15,2.9),(9.8,2.9))
    box(ax,7.3,.55,1.85,.7,'Mean token\nresiduals',PURPLE);box(ax,9.8,.55,1.85,.7,'2:1 fusion\nminimum class')
    arrow(ax,(6.7,.9),(7.3,.9));arrow(ax,(9.15,.9),(9.8,.9))
    arrow(ax,(10.7,2.55),(10.7,1.6),PURPLE,'--');arrow(ax,(10.7,1.6),(8.2,1.6),PURPLE,'--');arrow(ax,(8.2,1.6),(8.2,1.25),PURPLE,'--')
    save(fig,1)
    fig,ax=plt.subplots(figsize=(8.2,4.2));ax.set(xlim=(0,12),ylim=(0,5.8));ax.axis('off')
    ax.text(.05,5.5,'(a) Encoder and four-layer readout',weight='bold')
    box(ax,.1,4.15,1.4,.8,'192 × 192\nimage');box(ax,2.05,4.15,1.65,.8,'Patch embed\nblocks 1–8')
    arrow(ax,(1.5,4.55),(2.05,4.55));arrow(ax,(3.7,4.55),(4.15,4.55))
    for i in range(4):
        x=4.15+i*1.43
        box(ax,x,4.15,1.07,.8,f'Block {9+i}\n+ LUC',GREEN)
        if i<3:arrow(ax,(x+1.07,4.55),(x+1.43,4.55))
        arrow(ax,(x+.535,4.15),(x+.535,3.65),GREEN)
    ax.plot([4.685,8.975],[3.65,3.65],color=GREEN,lw=1)
    arrow(ax,(8.975,3.65),(10,3.65),GREEN)
    box(ax,10,3.25,1.7,.8,'Raw mean\nthen token L2',GREEN,9)
    ax.text(4.2,3.22,'144 patch tokens × 384; prefix tokens excluded',fontsize=9,color=GRAY)
    ax.text(.05,2.6,'(b) Correction at each selected block',weight='bold')
    box(ax,.1,1.2,1.45,.7,'Input X');box(ax,2.2,1.2,2.0,.7,'Native block\nY = B(X)')
    arrow(ax,(1.55,1.55),(2.2,1.55));box(ax,4.85,1.2,2.05,.7,'Patch update\nΔ = Yp − Xp')
    arrow(ax,(4.2,1.55),(4.85,1.55));box(ax,7.5,1.2,1.8,.7,'Mean update\nunit direction u',GREEN,9)
    arrow(ax,(6.9,1.55),(7.5,1.55));box(ax,9.9,1.2,1.8,.7,'C = 0.25 Δuuᵀ',GREEN,10)
    arrow(ax,(9.3,1.55),(9.9,1.55));arrow(ax,(10.8,1.2),(10.8,.65),GREEN)
    ax.text(10.8,.35,'Y′p = Yp − C',ha='center',fontsize=12,color=GREEN)
    ax.text(.1,.2,'All 12 blocks execute. Native attention and positional encoding remain unchanged.',fontsize=10,color=GRAY)
    save(fig,5)
def datafigs():
    closed=pd.read_csv(R/'reports/closed_raw.csv');raw=pd.read_csv(R/'reports/mechanism_raw.csv')
    test=closed[closed.split=='test']; ks=[1,4,16]
    fig,axes=plt.subplots(1,2,figsize=(10.7,3.65),gridspec_kw={'width_ratios':[1,1.15]})
    palette=[GRAY,'#CCBB44',PURPLE,'#66AABB',RED,GREEN]
    names=['1D-CNN','CNN-LSTM','MiniROCKET','SimpleShot-adapted','SubspaceAD-style','LUC-DINO']
    for name,col in zip(names,palette):
        g=test[test.method==name].groupby('K').f1.agg(['mean','std']).loc[ks]
        axes[0].plot(range(3),g['mean'],marker='o',ms=4,label=name,color=col,lw=1.6)
    axes[0].set(xticks=range(3),xticklabels=ks,xlabel='Labelled traces per class K',ylabel='Test macro-F1 (%)',ylim=(25,101))
    axes[0].legend(fontsize=8,loc='lower right',frameon=False);axes[0].set_title('(a) Matched support budgets',loc='left',fontsize=11)
    cls=pd.read_csv(R/'reports/per_class.csv');cls=cls[cls.split=='test']
    labels=['Car','Excav.','Tapping','Breaker','Water','Noise'];x=np.arange(6)
    for k,dx,col in [(1,-.16,BLUE),(16,.16,GREEN)]:
        g=cls[cls.K==k].groupby('cls').f1.agg(['mean','std'])
        axes[1].bar(x+dx,g['mean'],.30,yerr=g['std'],label=f'K = {k}',color=col,alpha=.9,error_kw={'lw':.7,'capsize':2})
    axes[1].set(xticks=x,xticklabels=labels,ylabel='LUC-DINO class F1 (%)',ylim=(0,105));axes[1].tick_params(axis='x',labelsize=8)
    axes[1].legend(frameon=False,fontsize=9);axes[1].set_title('(b) Low-support failure by class',loc='left',fontsize=11)
    fig.tight_layout(w_pad=2);save(fig,6)
    view=pd.read_csv(R/'reports/views_raw.csv');view=view[view.split=='test']
    fig,ax=plt.subplots(figsize=(7.3,3.1));labels=['STFT','Reshape','Equal fusion','LUC-DINO']
    for i,k in enumerate(ks):
        g=view[view.K==k].groupby('method').f1.agg(['mean','std']).loc[labels]
        ax.errorbar(np.arange(4)+(i-1)*.16,g['mean'],yerr=g['std'],fmt='o',ms=5,capsize=3,label=f'K = {k}',color=[GRAY,BLUE,GREEN][i],lw=1)
    ax.set(xticks=range(4),xticklabels=['log-STFT','Reshape','Dual 1:1','Dual 2:1'],ylabel='Test macro-F1 (%)',ylim=(35,102))
    ax.legend(frameon=False,ncol=3,fontsize=9,loc='lower right');fig.tight_layout();save(fig,7)
    fig,axes=plt.subplots(1,2,figsize=(10.7,3.2));val=raw[(raw.split=='validation')&(raw.K==16)]
    windows=[f'common_{i:02d}_{i+3:02d}' for i in range(1,10)]; depths=[1,2,3,4,6,12]
    native=val[val.method=='native'].f1.mean()
    for ax,ms,labs in [(axes[0],windows,[f'{i}–{i+3}' for i in range(1,10)]),(axes[1],[f'common_{13-n:02d}_12' for n in depths],[str(n) for n in depths])]:
        means=[val[val.method==m].f1.mean() for m in ms];ax.plot(range(len(ms)),means,'o-',color=BLUE,lw=1.5,ms=4)
        ix=ms.index('common_09_12');ax.scatter(ix,means[ix],s=65,color=GREEN,zorder=5)
        ax.axhline(native,color=GRAY,ls='--',lw=1,label='Native DINOv3');ax.set(xticks=range(len(ms)),xticklabels=labs,ylabel='Validation macro-F1 (%)',ylim=(90.5,94.6))
    axes[0].set_xlabel('Four-block correction window');axes[0].set_title('(a) Position with fixed block count',loc='left',fontsize=11)
    axes[1].set_xlabel('Number of trailing corrected blocks');axes[1].set_title('(b) Correction depth',loc='left',fontsize=11);axes[1].legend(frameon=False,fontsize=9,loc='lower left')
    fig.tight_layout(w_pad=2);save(fig,8)
    pairs=pd.read_csv(R/'reports/mechanism_paired.csv');pairs=pairs[(pairs.split=='test')&(pairs.K==16)]
    names=['native','random_mean','readout_only','opposite','norm_mean','fixed_shrink','energy_shrink','shuffle']
    labels=['Native DINOv3','Random direction mean','Readout-only correction','Opposite correction','Layerwise L2 readout','Fixed full-update shrinkage','Energy-matched shrinkage','Shuffled patch correction']
    fig,ax=plt.subplots(figsize=(8.2,3.8))
    for i,(name,lab) in enumerate(zip(names,labels)):
        g=pairs[pairs.reference==name].iloc[0];col=GREEN if g.p_t_holm<.05 else GRAY
        ax.errorbar(g.gain,i,xerr=[[g.gain-g.ci_low],[g.ci_high-g.gain]],fmt='o',ms=5,capsize=3,color=col,lw=1.3)
    ax.axvline(0,color=GRAY,ls='--',lw=.8);ax.set(yticks=range(len(names)),yticklabels=labels,xlabel='LUC-DINO minus control, macro-F1 (percentage points)');ax.invert_yaxis();fig.tight_layout();save(fig,9)
    dg=pd.read_csv(M/'reports/native_layer_diagnostics.csv')
    fig,axes=plt.subplots(1,2,figsize=(10.7,3.1))
    for v,c,l in [('log_stft',BLUE,'log-STFT'),('reshape64',PURPLE,'Reshape')]:
        g=dg[dg.view==v];axes[0].plot(g.block,100*g.common_energy,'o-',color=c,label=l,ms=3)
        axes[1].plot(g.block,g.update_ratio,'o-',color=c,label=l,ms=3)
    for ax in axes:ax.axvspan(8.5,12.5,color=GREEN,alpha=.08);ax.set(xlabel='Native transformer block',xticks=[1,3,5,7,9,12],xlim=(.5,12.5))
    axes[0].set(ylabel='Common-direction squared norm (%)',ylim=(0,105));axes[0].legend(frameon=False,fontsize=9)
    axes[1].set_ylabel('Update norm / input-state norm');axes[0].set_title('(a) Shared update direction',loc='left',fontsize=11);axes[1].set_title('(b) Relative update magnitude',loc='left',fontsize=11)
    fig.tight_layout(w_pad=2);save(fig,10)
if __name__=='__main__':schema();datafigs()
