from pathlib import Path
import json, shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.ticker import MaxNLocator

R=Path(__file__).resolve().parent
OUT=R/'figures';OUT.mkdir(exist_ok=True)
FINAL=R.parent/'luc_ppt_figures_20261202_0736/figures'
KS=[1,2,4,8,16];NAMES=['Car','Excavation','Manual tapping','Road breaker','Water','Noise']
SHORT=['Car','Excav.','Tapping','Breaker','Water','Noise']
BLUE='#0F4D92';TEAL='#42949E';RED='#B64342';GRAY='#767676'
plt.rcParams.update({'font.family':'Arial','font.size':8,'axes.titlesize':8.5,'axes.labelsize':8,
    'xtick.labelsize':8,'ytick.labelsize':8,'axes.linewidth':.65,'axes.spines.top':False,
    'axes.spines.right':False,'legend.frameon':False,'svg.fonttype':'none','pdf.fonttype':42,'ps.fonttype':42})
DATA=[np.load(R/f'maps_{v}.npz') for v in ['log_stft','reshape64']]
TRUE=np.stack([z['residuals'][:,np.arange(6),np.arange(6)].reshape(5,6,12,12) for z in DATA])
vmin=float(TRUE.min());vmax=float(TRUE.max())
NORM=Normalize(vmin,vmax)
CMAP=LinearSegmentedColormap.from_list('residual',['#102B57','#2166A5','#67A9CF','#D1E5F0','#F7F3E8','#F1B77C','#D56643','#A32938'])
ex=pd.read_csv(R/'reports/examples.csv')
summary=pd.read_csv(R/'reports/summary.csv');test=summary[summary.split=='test'].set_index('K').loc[KS]

def save(fig,name):
    for ext in ['png','pdf','svg']:
        p=OUT/f'{name}.{ext}';fig.savefig(p,dpi=450,facecolor='white',bbox_inches='tight',pad_inches=.06)
        shutil.copy2(p,FINAL/p.name)
    plt.close(fig)

def stats_axes(fig,rect,letters=('c','d','e')):
    left,bottom,width,height=rect
    axes=[fig.add_axes([left+j*width/3+.035,bottom,width/3-.085,height]) for j in range(3)]
    x=np.arange(5)
    a,b,c=axes
    for metric,col,label in [('f1',BLUE,'Macro-F1'),('accuracy',TEAL,'Accuracy')]:
        a.errorbar(x,test[f'{metric}_mean'],yerr=test[f'{metric}_std'],color=col,lw=1.15,marker='o',ms=3,capsize=2,label=label)
    a.set_ylabel('Test recognition (%)');a.set_ylim(50,101);a.legend(fontsize=7.5,loc='lower right',handlelength=1.0,labelspacing=.2)
    a.set_title(f'({letters[0]}) Recognition',loc='left',fontweight='bold')
    for key,col,label in [('true',BLUE,'Correct class'),('wrong',RED,'Nearest rival')]:
        b.errorbar(x,test[f'{key}_residual_balanced_mean'],yerr=test[f'{key}_residual_balanced_std'],color=col,lw=1.15,marker='o',ms=3,capsize=2,label=label)
    b.set_ylabel('Mean class distance');b.set_ylim(.17,.4);b.legend(fontsize=7.5,loc='upper right',handlelength=1.0,labelspacing=.2)
    b.set_title(f'({letters[1]}) Both distances fall',loc='left',fontweight='bold')
    c.errorbar(x,test.margin_balanced_mean,yerr=test.margin_balanced_std,color=BLUE,lw=1.15,marker='o',ms=3,capsize=2)
    c.set_ylabel('Mean margin');c.set_ylim(.025,.07)
    c.set_title(f'({letters[2]}) Gap is non-monotonic',loc='left',fontweight='bold')
    for ax in axes:
        ax.set_xticks(x,KS);ax.set_xlabel('Supports per class, K',fontsize=8)
        ax.yaxis.set_major_locator(MaxNLocator(4));ax.tick_params(length=3,pad=2)
    return axes

def pair_figure(pair,name,with_stats=False):
    fig=plt.figure(figsize=(6.65,8.2 if with_stats else 6.5))
    # Absolute column alignment keeps both views and all K directly comparable.
    left=.13;cw=.123;gap=.018;xs=[left+i*(cw+gap) for i in range(6)]
    group_top=[.955,.585] if with_stats else [.96,.47]
    mh=.09 if with_stats else .135
    for group,(c,top) in enumerate(zip(pair,group_top)):
        fig.text(.015,top,f'({chr(97+group)}) {NAMES[c]}',fontweight='bold',fontsize=9,va='top')
        fig.text(.985,top,f'Validation record {int(DATA[0]["record_ids"][c])} | support draw 0',ha='right',va='top',fontsize=8,color=GRAY)
        wa=fig.add_axes([left,top-.077,.82,.041 if with_stats else .047])
        wa.plot(np.arange(4096),DATA[0]['raw'][c],lw=.45,color=BLUE)
        wa.set_xlim(0,4095);wa.set_xticks([0,4095],['0','4095']);wa.set_yticks([])
        wa.tick_params(axis='x',labelsize=8,pad=1,length=2)
        wa.text(-.025,.5,'Waveform',transform=wa.transAxes,ha='right',va='center',fontsize=8)
        y0=top-.105-mh
        for vi,label in enumerate(['Log-STFT','Reshape']):
            yy=y0-vi*(mh+.021)
            fig.text(.115,yy+mh/2,label,ha='right',va='center',fontsize=8)
            for j in range(6):
                ax=fig.add_axes([xs[j],yy,cw,mh])
                if j==0:ax.imshow(DATA[vi]['inputs'][c],cmap='gray',vmin=0,vmax=1,interpolation='nearest',aspect='equal')
                else:ax.imshow(TRUE[vi,j-1,c],cmap=CMAP,norm=NORM,interpolation='nearest',aspect='equal')
                ax.set_xticks([]);ax.set_yticks([])
                for sp in ax.spines.values():sp.set_visible(True);sp.set_linewidth(.4);sp.set_color('#C0C7D0')
                if vi==0:ax.set_title('Fixed input' if j==0 else f'K = {KS[j-1]}',fontsize=8,pad=3)
        yy=y0-(mh+.021)-.013
        fig.text(.115,yy,'Prediction\nMargin',ha='right',va='top',fontsize=8,linespacing=1.3)
        for j,k in enumerate(KS):
            row=ex[(ex.cls==NAMES[c])&(ex.K==k)].iloc[0]
            cc=BLUE if row.prediction==NAMES[c] else RED
            pred=SHORT[NAMES.index(row.prediction)]
            fig.text(xs[j+1]+cw/2,yy,f'{pred}\n{row.margin:+.3f}',ha='center',va='top',fontsize=8,color=cc,linespacing=1.3)
    cby=.155 if with_stats else .005
    if with_stats:
        # Place one shared map legend between example panels and aggregate plots.
        cby=.213
    ca=fig.add_axes([.36,cby,.44,.009 if with_stats else .012])
    cb=fig.colorbar(plt.cm.ScalarMappable(norm=NORM,cmap=CMAP),cax=ca,orientation='horizontal')
    cb.ax.tick_params(labelsize=8,length=2,pad=1)
    cb.set_label('True-class patch residual: lower = closer to class subspace',fontsize=8,labelpad=2)
    if with_stats:stats_axes(fig,(.025,.02,.97,.125))
    save(fig,name)

pair_figure([0,2],'Figure10_SupportBudget_Residuals',True)
for pair,name in [([0,1],'FigureS05_SupportBudget_Car_Excavation'),([2,3],'FigureS06_SupportBudget_Tapping_Breaker'),([4,5],'FigureS07_SupportBudget_Water_Noise')]:pair_figure(pair,name)
fig=plt.figure(figsize=(7.7,2.65));stats_axes(fig,(.035,.19,.94,.67),('a','b','c'));save(fig,'SupportBudget_Statistics')
(R/'figure_manifest.json').write_text(json.dumps(dict(scale=dict(vmin=vmin,vmax=vmax,normalisation='one global min/max over both views, all six fixed examples and all five K',interpolation='nearest'),
    main_records=[int(DATA[0]['record_ids'][i]) for i in [0,2]],example_split='validation',aggregate_split='test',seed=0,
    main='Figure10_SupportBudget_Residuals',supplement=['FigureS05_SupportBudget_Car_Excavation','FigureS06_SupportBudget_Tapping_Breaker','FigureS07_SupportBudget_Water_Noise']),indent=2),encoding='utf-8')
print(json.dumps({'vmin':vmin,'vmax':vmax,'files':[p.name for p in OUT.glob('*.png')]}))
