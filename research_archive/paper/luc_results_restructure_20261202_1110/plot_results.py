"""Adapted plotting conventions from Chen Liu, figures4papers (CC BY-NC 4.0).
Sources: scientific-figure-making/references/{api,design-theory}.md;
figure_VIGIL/plot_posttraining.py; figure_RNAGenScape/plot_sweep.py.
Changes: OTDR inputs, paired-error charts, scientific units and print-size layout.
No source-paper example results enter these figures.
"""
from pathlib import Path
import json,hashlib,shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
R=Path(__file__).resolve().parent;P=R.parent;A=P/'luc_dino_reconstruction_20261201';M=P/'dinov3_update_mechanism_20261201'
OUT=P/'luc_ppt_figures_20261202_0736/figures';BACK=OUT/'backup_before_results_20261202_1110';BACK.mkdir(exist_ok=True)
BLUE='#0F4D92';BLUE2='#3775BA';TEAL='#42949E';RED='#B64342';PINK='#E9A6A1';GREEN='#8BCF8B';GRAY='#767676';VIOLET='#9A4D8E'
plt.rcParams.update({'font.family':'Arial','font.size':10,'axes.labelsize':10,'axes.titlesize':11,'axes.linewidth':1.15,'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False,'svg.fonttype':'none','pdf.fonttype':42,'savefig.facecolor':'white'})
manifest=[]
def save(fig,n):
    fig.tight_layout(pad=1.1)
    for ext in ['png','pdf','svg']:
        p=OUT/f'Figure{n:02d}.{ext}'
        if p.exists() and not (BACK/p.name).exists():shutil.copy2(p,BACK/p.name)
        fig.savefig(p,dpi=450,bbox_inches='tight',pad_inches=.06)
        manifest.append(dict(file=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    plt.close(fig)
def title(ax,s):ax.set_title(s,loc='left',pad=10,fontweight='bold')
def traces():
    config=json.loads(Path('C:/Users/rong/phi-otdr-dualview-subspace/local/data.json').read_text(encoding='utf-8'))
    x=np.load(config['traces'],mmap_mode='r');y=np.load(config['labels']);train=np.load(config['split'])['train']
    fig,axs=plt.subplots(2,3,figsize=(10,4.0),sharex=True);data={};ids=[]
    for c,(ax,name) in enumerate(zip(axs.flat,['Car','Excavation','Manual tapping','Road breaker','Water','Noise'])):
        candidates=train[y[train]==c];pool=candidates[np.linspace(0,len(candidates)-1,min(256,len(candidates)),dtype=int)]
        rms=[]
        for i in pool:
            z=np.array(x[i],np.float32);z-=z.mean();rms.append(float(np.sqrt(np.mean(z*z))))
        ix=int(pool[np.argmin(abs(np.array(rms)-np.median(rms)))]);ids.append(ix)
        z=np.array(x[ix],np.float32);z-=z.mean();z/=max(float(np.sqrt(np.mean(z*z))),1e-6);data[name]=z
        ax.plot(np.arange(4096),z,color=BLUE,lw=.75);title(ax,f'({chr(97+c)}) {name}')
        ax.text(.98,.92,f'n = {(y==c).sum():,}',transform=ax.transAxes,ha='right',va='top',fontsize=9,color=GRAY,bbox={'facecolor':'white','edgecolor':'none','alpha':.9,'pad':1.5})
        ax.set_xlim(0,4095);ax.set_xticks([0,2048,4095])
        if c>=3:ax.set_xlabel('Sample index')
        if c%3==0:ax.set_ylabel('Normalised amplitude')
    np.savez_compressed(R/'reports/representative_traces.npz',**data,indices=ids);save(fig,5)
def results():
    d=pd.read_csv(A/'reports/closed_raw.csv');d=d[d.split=='test']
    names=['1D-CNN','CNN-LSTM','MiniROCKET','SimpleShot-adapted','SubspaceAD-style','LUC-DINO'];colors=[GRAY,PINK,VIOLET,TEAL,RED,BLUE];marks=['s','^','D','v','P','o']
    fig,axs=plt.subplots(1,2,figsize=(10,3.6))
    for name,col,mk in zip(names,colors,marks):
        g=d[d.method==name].groupby('K').f1.agg(['mean','std']).loc[[1,4,16]]
        axs[0].errorbar([0,1,2],g['mean'],yerr=g['std'],marker=mk,color=col,capsize=2,lw=1.5,ms=4,label=name.replace('LUC-DINO','LUC-DINO (Proposed)').replace('SimpleShot-adapted','SimpleShot adapted'))
    axs[0].set(xticks=[0,1,2],xticklabels=[1,4,16],xlabel='Labelled traces per class K',ylabel='Test macro-F1 (%)',ylim=(20,102));title(axs[0],'(a) Matched support budgets')
    axs[0].legend(fontsize=8,loc='lower right',ncol=2,columnspacing=.7,handlelength=1.3)
    for i,(name,col,mk) in enumerate(zip(names,colors,marks)):
        z=d[(d.method==name)&(d.K==16)];axs[1].errorbar(z.accuracy.mean(),z.f1.mean(),xerr=z.accuracy.std(),yerr=z.f1.std(),fmt=mk,color=col,capsize=2,ms=6)
        lab=name.replace('LUC-DINO','Proposed').replace('SimpleShot-adapted','SimpleShot').replace('SubspaceAD-style','SubspaceAD-style')
        dx,dy={'LUC-DINO':(-5,9),'SimpleShot-adapted':(-8,-15),'SubspaceAD-style':(-8,10),'1D-CNN':(7,5),'CNN-LSTM':(7,0),'MiniROCKET':(7,-10)}[name]
        axs[1].annotate(lab,(z.accuracy.mean(),z.f1.mean()),xytext=(dx,dy),textcoords='offset points',fontsize=8,ha='right' if dx<0 else 'left',color=col)
    axs[1].set(xlabel='Test accuracy (%)',ylabel='Test macro-F1 (%)',xlim=(70,100),ylim=(63,99));title(axs[1],'(b) Overall and class-balanced performance')
    save(fig,6)
    cm=np.load(R/'reports/confusions.npz');fig,axs=plt.subplots(1,2,figsize=(10,4.05));labs=['Car','Excav.','Tapping','Breaker','Water','Noise'];cmap=LinearSegmentedColormap.from_list('paperblue',['#FFFFFF','#BFD6EA',BLUE])
    for ax,k in zip(axs,[1,16]):
        values=cm[f'row_percent_K{k}'].mean(0);im=ax.imshow(values,vmin=0,vmax=100,cmap=cmap)
        for i in range(6):
            for j in range(6):ax.text(j,i,f'{values[i,j]:.1f}',ha='center',va='center',fontsize=8,color='white' if values[i,j]>65 else '#222222')
        ax.set(xticks=range(6),xticklabels=labs,yticks=range(6),yticklabels=labs,xlabel='Predicted class',ylabel='True class');ax.tick_params(length=0,labelsize=8)
        title(ax,f'({"a" if k==1 else "b"}) K = {k}')
        fig.colorbar(im,ax=ax,fraction=.046,pad=.03,label='Mean within-class percentage')
    save(fig,7)
    v=pd.read_csv(A/'reports/views_raw.csv');v=v[v.split=='test'];fig,axs=plt.subplots(1,2,figsize=(10,3.6),gridspec_kw={'width_ratios':[1,1.2]})
    for j,k in enumerate([1,4,16]):
        g=v[v.K==k].groupby('method').f1.agg(['mean','std']).loc[['STFT','Reshape','Equal fusion','LUC-DINO']]
        axs[0].errorbar(np.arange(4)+(j-1)*.15,g['mean'],yerr=g['std'],fmt=['s','^','o'][j],color=[GRAY,TEAL,BLUE][j],capsize=2,label=f'K = {k}',ms=5,lw=1)
    axs[0].set(xticks=range(4),xticklabels=['log-STFT','Reshape','Dual 1:1','Dual 2:1'],ylabel='Test macro-F1 (%)',ylim=(35,103));axs[0].tick_params(axis='x',labelsize=8);axs[0].legend(fontsize=9,ncol=3,loc='lower right');title(axs[0],'(a) Views and fusion')
    pairs=pd.read_csv(A/'reports/mechanism_paired.csv');pairs=pairs[(pairs.split=='test')&(pairs.K==16)]
    names=['native','random_mean','readout_only','opposite','norm_mean','fixed_shrink','energy_shrink','shuffle'];labels=['Native DINOv3','Random direction mean','Readout-only correction','Opposite correction','Per-layer L2 readout','Fixed update shrinkage','Energy-matched shrinkage','Shuffled correction']
    for i,n in enumerate(names):
        z=pairs[pairs.reference==n].iloc[0];col=BLUE if z.p_t_holm<.05 else GRAY
        axs[1].errorbar(z.gain,i,xerr=[[z.gain-z.ci_low],[z.ci_high-z.gain]],fmt='o',color=col,capsize=3,ms=4,lw=1.2)
    axs[1].axvline(0,color=GRAY,ls='--',lw=.8);axs[1].set(yticks=range(8),yticklabels=labels,xlabel='Proposed minus control (F1 percentage points)');axs[1].tick_params(axis='y',labelsize=8);axs[1].invert_yaxis();title(axs[1],'(b) Incremental correction effects, K = 16')
    save(fig,8)
    raw=pd.read_csv(A/'reports/mechanism_raw.csv');val=raw[(raw.split=='validation')&(raw.K==16)];fig,axs=plt.subplots(1,3,figsize=(10.6,3.1))
    groups=[[f'common_{i:02d}_{i+3:02d}' for i in range(1,10)],[f'common_{13-n:02d}_12' for n in [1,2,3,4,6,12]]]
    native=val[val.method=='native'].f1.mean()
    for ax,ms,labs in zip(axs[:2],groups,[[f'{i}-{i+3}' for i in range(1,10)],[1,2,3,4,6,12]]):
        means=[val[val.method==n].f1.mean() for n in ms];ax.plot(range(len(ms)),means,'o-',color=BLUE2,ms=3,lw=1.5);j=ms.index('common_09_12');ax.scatter(j,means[j],color=BLUE,s=55,zorder=3)
        ax.axhline(native,color=GRAY,ls='--',lw=.8);ax.set(xticks=range(len(ms)),xticklabels=labs,ylim=(90.5,94.6));ax.tick_params(axis='x',labelsize=7)
    axs[0].set(ylabel='Validation macro-F1 (%)',xlabel='Four-block window');axs[1].set_xlabel('Trailing corrected blocks');title(axs[0],'(a) Position');title(axs[1],'(b) Depth')
    st=pd.read_csv(R/'strength/raw.csv').groupby('gamma').f1.agg(['mean','std']);axs[2].errorbar(st.index,st['mean'],yerr=st['std'],fmt='o-',color=BLUE2,lw=1.5,capsize=3,ms=4);axs[2].scatter(.25,st.loc[.25,'mean'],s=65,color=BLUE,zorder=4)
    axs[2].set(xlabel='Correction strength γ',ylabel='Validation macro-F1 (%)',xticks=[0,.25,.5,1],ylim=(92.5,95.6));title(axs[2],'(c) Strength')
    save(fig,9)
    p=pd.read_csv(R/'resources/preparation_raw.csv');q=pd.read_csv(R/'resources/inference_by_seed.csv');m=pd.read_csv(R/'resources/memory_raw.csv')
    fig,axs=plt.subplots(1,3,figsize=(10.6,3.2));names=['1D-CNN','Native DINOv3','LUC-DINO'];short=['1D-CNN','Native','Proposed'];cols=[PINK,TEAL,BLUE]
    for j,n in enumerate(names):
        z=p[p.method==n].seconds;axs[0].bar(j,z.mean(),yerr=z.std(),color=cols[j],edgecolor='#333333',lw=.6,capsize=3,width=.6);axs[0].text(j,z.mean()+.12,f'{z.mean():.3f}',ha='center',fontsize=8)
        for batch,dx,mk in [(1,-.10,'o'),(24,.10,'s')]:
            z=q[(q.method==n)&(q.batch==batch)].seconds*1000/batch
            axs[1].errorbar(j+dx,z.mean(),yerr=z.std(),color=cols[j],fmt=mk,ms=6,capsize=2,mfc=cols[j] if batch==1 else 'white',label=f'Batch {batch}' if j==0 else None)
        a=p[p.method==n].peak_bytes/2**20;u=m[(m.method==n)&(m.batch==24)].peak_bytes/2**20
        axs[2].bar(j-.16,a.mean(),.3,color=cols[j],edgecolor='#333333',lw=.6,label='Preparation' if j==0 else None);axs[2].bar(j+.16,u.mean(),.3,color=cols[j],alpha=.45,hatch='//',edgecolor='#333333',lw=.6,label='Query, batch 24' if j==0 else None)
    for ax in axs:ax.set(xticks=range(3),xticklabels=short);ax.tick_params(axis='x',labelsize=9)
    axs[0].set(ylabel='Preparation time (s)',ylim=(0,4.4));title(axs[0],'(a) Fit 96 labelled supports')
    axs[1].set(ylabel='Query time per trace (ms)',yscale='log');axs[1].legend(fontsize=8);title(axs[1],'(b) Raw trace to prediction')
    axs[2].set(ylabel='Peak allocated GPU memory (MiB)',ylim=(0,410));axs[2].legend(fontsize=8);title(axs[2],'(c) Preparation and query memory')
    save(fig,10)
    dg=pd.read_csv(M/'reports/native_layer_diagnostics.csv');fig,axs=plt.subplots(1,2,figsize=(10,3))
    for v,c,name in [('log_stft',BLUE,'log-STFT'),('reshape64',TEAL,'Reshape')]:
        z=dg[dg.view==v];axs[0].plot(z.block,z.common_energy*100,'o-',color=c,ms=3,label=name,lw=1.6);axs[1].plot(z.block,z.update_ratio,'o-',color=c,ms=3,label=name,lw=1.6)
    for ax in axs:ax.axvspan(8.5,12.5,color=GREEN,alpha=.25);ax.set(xlabel='Native transformer block',xticks=[1,3,5,7,9,12],xlim=(.5,12.5))
    axs[0].set(ylabel='Aligned squared update norm (%)',ylim=(0,105));axs[0].legend(fontsize=9);axs[1].set_ylabel('Update norm / input-state norm');title(axs[0],'(a) Common-direction concentration');title(axs[1],'(b) Update magnitude');save(fig,11)
if __name__=='__main__':
    traces();results()
    (R/'figure_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    dest=OUT/'results_sources_20261202';dest.mkdir(exist_ok=True)
    shutil.copy2(__file__,dest/'plot_results.py');shutil.copy2(Path('C:/Users/rong/draw/figures4papers-main/LICENSE'),dest/'figures4papers_LICENSE.txt')
    (dest/'README.md').write_text('Plotting adapted from Chen Liu, figures4papers: https://github.com/ChenLiu-1996/figures4papers (CC BY-NC 4.0). Source examples: figure_VIGIL/plot_posttraining.py and figure_RNAGenScape/plot_sweep.py. Changes: OTDR data, error bars, confusion analysis and publication-scale layouts. No original example data reused. Run the master script at '+str(R/'plot_results.py')+'. Private raw traces stay local. Figures05–11 replace prior numbering; older assets are backed up. SVGs preserve editable text and vector paths.\n',encoding='utf-8')
    print('Rendered figures 5 through 11')
