"""Redraw six full waveforms without relabelling or stretching local crops."""
from pathlib import Path
import hashlib
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

R = Path(__file__).resolve().parent
P = R.parent
OUT = R / 'build'
OUT.mkdir(exist_ok=True)
archive = P / '六类信号与双分支图示_20261130/plotted_arrays.npz'
z = np.load(archive)
ids, raw = z['record_ids'], z['raw']
x, spec, resh = z['normalized'], z['stft'], z['reshape']
paths = json.loads(Path('C:/Users/rong/phi-otdr-dualview-subspace/local/data.json').read_text(encoding='utf-8'))
traces = np.load(paths['traces'], mmap_mode='r')
labels = np.load(paths['labels'], mmap_mode='r')
split = np.load(paths['split'])
val = split['val'] if 'val' in split else split['validation']
assert np.array_equal(raw, traces[ids])
assert np.array_equal(ids, [val[labels[val] == c][0] for c in range(6)])
assert raw.shape == (6, 4096)
assert np.array_equal(resh, x.reshape(6, 64, 64))
minimum = raw.astype(np.float64).min(axis=1, keepdims=True)
span = raw.astype(np.float64).max(axis=1, keepdims=True) - minimum
display = (raw.astype(np.float64) - minimum) / span
assert np.isfinite(display).all()
assert np.all(display.min(axis=1) == 0) and np.all(display.max(axis=1) == 1)
prior = json.loads((P / 'luc_normalized_figures_20261203/windows.json').read_text(encoding='utf-8'))

BLUE, GOLD = '#0F4D92', '#B8860B'
plt.rcParams.update({'font.family':'Arial','font.size':8,'axes.titlesize':9,'axes.labelsize':8,
 'xtick.labelsize':7,'ytick.labelsize':7,'axes.linewidth':.7,'lines.linewidth':.65,
 'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False,
 'svg.fonttype':'none','pdf.fonttype':42,'ps.fonttype':42,'axes.unicode_minus':False,
 'path.simplify':False})
names = ['Car','Excavation','Manual tapping','Road breaker','Water','Noise']
fig, axes = plt.subplots(6,3,figsize=(6.65,8.35),gridspec_kw={'width_ratios':[1.25,1,1]})
fig.subplots_adjust(left=.09,right=.985,top=.945,bottom=.11,wspace=.45,hspace=.72)
frame = np.arange(129)*32
vmax = float(spec.max())
windows, checks = [], []
for c, name in enumerate(names):
    a,b,d = axes[c]
    start = int(np.argmax(np.convolve(x[c]**2, np.ones(128)/128, 'valid')))
    end = start+127
    assert (start,end) == (prior[c]['start'],prior[c]['end'])
    line, = a.plot(np.arange(4096),display[c],color=BLUE,lw=.45)
    a.axvspan(start,end,color=GOLD,alpha=.25,lw=0)
    a.set_xlim(0,4096)
    a.set_xticks([0,1024,2048,3072,4096])
    a.set_ylim(0,1)
    a.set_yticks([0,.5,1])
    a.set_title(f'({chr(97+c)}) {name}',loc='left',fontweight='bold',fontsize=8,pad=3)
    sel=(frame>=max(0,start-128))&(frame<=min(4096,end+128))
    f=frame[sel]
    im1=b.imshow(spec[c][:,sel],origin='upper',aspect='auto',extent=[f[0]-16,f[-1]+16,.5+1/256,-1/256],cmap='magma',vmin=0,vmax=vmax,interpolation='nearest')
    b.axvspan(start,end,facecolor='none',edgecolor=GOLD,lw=1)
    b.set_ylim(.5,0)
    b.set_xticks([start,end])
    b.set_yticks([0,.25,.5])
    r0,r1=start//64,end//64
    ra,rb=max(0,r0-1),min(63,r1+1)
    im2=d.imshow(resh[c,ra:rb+1],origin='upper',aspect='auto',extent=[-.5,63.5,rb+.5,ra-.5],cmap='RdBu_r',vmin=-3,vmax=3,interpolation='nearest')
    segments=[]
    for row in range(r0,r1+1):
        col0=max(start,row*64)-row*64
        col1=min(end,row*64+63)-row*64
        d.add_patch(Rectangle((col0-.5,row-.5),col1-col0+1,1,facecolor='none',edgecolor=GOLD,lw=1))
        segments.append([row,col0,col1])
    assert segments==prior[c]['reshape_segments_row_col0_col1']
    assert np.array_equal(np.concatenate([resh[c,row,j:k+1] for row,j,k in segments]),x[c,start:end+1])
    d.set_xticks([0,32,63])
    d.set_yticks(range(ra,rb+1))
    for q in [a,b,d]:q.tick_params(axis='both',labelsize=6.5,pad=2)
    a.tick_params(axis='x',labelsize=5.8)
    # The plot endpoint is a frame boundary, not an extra measured sample.
    assert len(line.get_xdata()) == 4096
    assert np.array_equal(line.get_xdata(), np.arange(4096))
    assert np.array_equal(line.get_ydata(), display[c])
    assert tuple(a.get_xlim()) == (0.,4096.)
    checks.append({'class':name,'points':len(line.get_xdata()),'data_indices':[0,4095],
                   'axis_limits':list(a.get_xlim()),'ticks':a.get_xticks().tolist(),
                   'complete_trace_exact':True})
    windows.append({'class':name,'record_id':int(ids[c]),'start':start,'end':end,
                    'reshape_segments_row_col0_col1':segments,'wave_context':[0,4095]})
for ax,title in zip(axes[0],['Full waveform','Log-STFT detail','Reshape detail']):
    pos=ax.get_position()
    fig.text((pos.x0+pos.x1)/2,.985,title,ha='center',va='top',fontweight='bold',fontsize=9)
axes[-1,0].set_xlabel('Sample index',fontsize=7)
axes[-1,1].set_xlabel('Frame centre (sample)',fontsize=7)
axes[-1,2].set_xlabel('Column index',fontsize=7)
fig.text(.012,.52,'Normalised amplitude',rotation=90,va='center',fontsize=7)
fig.text(.392,.52,'Frequency (cycles/sample)',rotation=90,va='center',fontsize=7)
fig.text(.725,.52,'Row index',rotation=90,va='center',fontsize=7)
for left,im,label,ticks,extend in [(.43,im1,'Log magnitude',[0,round(vmax/2,1),round(vmax,1)],'neither'),(.78,im2,'AC RMS units',[-3,0,3],'both')]:
    ca=fig.add_axes([left,.045,.18,.012])
    cb=fig.colorbar(im,cax=ca,orientation='horizontal',ticks=ticks,extend=extend)
    cb.ax.tick_params(labelsize=6.5,pad=2)
    cb.set_label(label,fontsize=7,labelpad=2)
for ext in ['png','pdf','svg']:
    fig.savefig(OUT/f'Figure05.{ext}',dpi=450,facecolor='white',bbox_inches='tight',pad_inches=.06)
plt.close(fig)
(R/'windows.json').write_text(json.dumps(windows,indent=2),encoding='utf-8')
report={'source_archive':str(archive),'source_sha256':hashlib.sha256(archive.read_bytes()).hexdigest(),
        'record_ids':ids.tolist(),'records_match_dataset':True,'selection_unchanged':True,
        'normalisation':'whole-trace min-max display scaling to [0,1]',
        'waveforms':checks,'transform_crops_unchanged':True,
        'no_resampling_or_interpolation_of_waveforms':True,'no_model_or_results_change':True}
(R/'figure_verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print('Saved Figure05 PNG/PDF/SVG; all six complete traces verified on axis 0–4096.')
