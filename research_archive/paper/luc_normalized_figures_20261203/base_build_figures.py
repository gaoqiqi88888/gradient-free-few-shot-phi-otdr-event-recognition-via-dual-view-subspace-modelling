"""English signal figures. No encoder loading, fitting or gradient computation."""
from pathlib import Path
import ast, json, hashlib
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator

R=Path('C:/Users/rong/paper/luc_signal_views_20261202_1527')
P=R.parent
A=P/'六类信号与双分支图示_20261130'
OUT=R/'build'
OUT.mkdir(parents=True,exist_ok=True)
meta=json.loads((A/'provenance.json').read_text(encoding='utf-8'))
z=np.load(A/'plotted_arrays.npz')
ids=z['record_ids']
paths=json.loads(Path('C:/Users/rong/phi-otdr-dualview-subspace/local/data.json').read_text(encoding='utf-8'))
raw=np.load(paths['traces'],mmap_mode='r')[ids].copy()
labels=np.load(paths['labels'],mmap_mode='r')
splits=np.load(paths['split'])
val=splits['val'] if 'val' in splits else splits['validation']
assert np.array_equal(ids,np.array([val[labels[val]==c][0] for c in range(6)]))
assert np.array_equal(raw,z['raw'])
# Execute only the three preprocessing definitions from the experimental source.
# This avoids importing its training / backbone setup or introducing a new transform.
src=P/'otdr_fewshot_screen_20261115/run_screen.py'
tree=ast.parse(src.read_text(encoding='utf-8'))
functions=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ['normalize_traces','standardize_images','make_images']]
ns={'np':np,'torch':torch,'F':F}
exec(compile(ast.Module(body=functions,type_ignores=[]),str(src),'exec'),ns)
torch.set_num_threads(4)
x=ns['normalize_traces'](torch.from_numpy(raw))
spec=torch.log1p(torch.stft(x,n_fft=128,hop_length=32,win_length=128,window=torch.hann_window(128),center=True,return_complex=True).abs()).numpy()
resh=x.numpy().reshape(6,64,64)
inputs={}
for v in ['log_stft','reshape64']:
    tensor=ns['make_images'](raw,v,192,torch.device('cpu'))
    inputs[v]=(tensor[:,0]*.229+.485).numpy()
    assert inputs[v].shape==(6,192,192)
    assert np.isfinite(inputs[v]).all()
    assert inputs[v].min()>-1e-6 and inputs[v].max()<1+1e-6
np.testing.assert_allclose(spec,z['stft'],atol=2e-5)
np.testing.assert_allclose(resh,z['reshape'],atol=2e-6)
c=2
start=int(np.argmax(np.convolve(x[c].numpy()**2,np.ones(128)/128,'valid')))
end=start+127
assert (start,end)==(2176,2303)

# Figures4papers house palette and vector export conventions, sized for a 6.7-in manuscript column.
BLUE='#0F4D92'; GOLD='#B8860B'; TEAL='#42949E'
plt.rcParams.update({'font.family':'Arial','font.size':8,'axes.titlesize':9,'axes.labelsize':8,
 'xtick.labelsize':7,'ytick.labelsize':7,'axes.linewidth':.7,'lines.linewidth':.65,
 'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False,
 'svg.fonttype':'none','pdf.fonttype':42,'ps.fonttype':42,'axes.unicode_minus':False})
def save(fig,name):
    for ext in ['png','pdf','svg']:
        fig.savefig(OUT/f'{name}.{ext}',dpi=450,facecolor='white',bbox_inches='tight',pad_inches=.06)
    plt.close(fig)

names=['Car','Excavation','Manual tapping','Road breaker','Water','Noise']
minimum=raw.astype(np.float64).min(axis=1,keepdims=True)
span=raw.astype(np.float64).max(axis=1,keepdims=True)-minimum
assert (span>0).all()
display=(raw.astype(np.float64)-minimum)/span
assert np.isfinite(display).all()
assert np.all(display.min(axis=1)==0) and np.all(display.max(axis=1)==1)
fig=plt.figure(figsize=(6.65,7.75))
gs=fig.add_gridspec(6,3,width_ratios=[2.7,1,1],left=.09,right=.985,top=.94,bottom=.09,hspace=.48,wspace=.25)
axes=[]
for i,name in enumerate(names):
    ax=fig.add_subplot(gs[i,0]);axes.append(ax)
    ax.plot(np.arange(4096),display[i],color=BLUE,lw=.45)
    ax.set_xlim(0,4095);ax.set_xticks([0,1024,2048,3072,4095])
    ax.set_ylim(0,1);ax.set_yticks([0,.5,1])
    ax.set_title(f'({chr(97+i)}) {name}',loc='left',pad=3,fontweight='bold')
    if i==c:ax.axvspan(start,end,color=GOLD,alpha=.22,lw=0)
    if i<5:ax.set_xticklabels([])
    else:ax.set_xlabel('Sample index')
    for j,v in enumerate(['log_stft','reshape64']):
        imax=fig.add_subplot(gs[i,j+1]);imax.imshow(inputs[v][i],cmap='gray',vmin=0,vmax=1,origin='upper',interpolation='nearest')
        imax.set_xticks([]);imax.set_yticks([])
        for spine in imax.spines.values():spine.set_visible(True);spine.set_color('#888888');spine.set_linewidth(.4)
        if i==0:imax.set_title(['Log-STFT input','Reshape input'][j],fontsize=9,pad=9,fontweight='bold')
fig.text(.34,.987,'Normalised waveform',ha='center',va='top',fontsize=9,fontweight='bold')
fig.text(.012,.52,'Normalised amplitude',ha='center',va='center',rotation=90,fontsize=9)
cax=fig.add_axes([.69,.027,.23,.012])
cb=fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0,1),cmap='gray'),cax=cax,orientation='horizontal',ticks=[0,.5,1])
cb.set_label('Input grayscale value',fontsize=7,labelpad=1)
fig.text(.09,.012,'Each view: 192 × 192 pixels',fontsize=8,va='center')
save(fig,'Figure04')

# Exact local coordinate illustration on source arrays, before image resizing.
fig,ax=plt.subplots(1,3,figsize=(6.65,2.35),gridspec_kw={'width_ratios':[1.15,1.1,1]})
fig.subplots_adjust(left=.085,right=.98,bottom=.24,top=.83,wspace=.65)
lo,hi=start-64,end+65
ax[0].plot(np.arange(lo,hi+1),x[c,lo:hi+1].numpy(),color=BLUE,lw=.8)
ax[0].axvspan(start,end,color=GOLD,alpha=.22,lw=0)
ax[0].set_xlim(lo,hi);ax[0].set_xticks([lo,start,end,hi]);ax[0].tick_params(axis='x',rotation=45,labelsize=6.5)
ax[0].set_xlabel('Sample index');ax[0].set_ylabel('AC RMS units');ax[0].set_title('(a) Waveform detail',loc='left',fontweight='bold')
frame=np.arange(129)*32
sel=(frame>=start-160)&(frame<=end+160)
f=frame[sel]
im=ax[1].imshow(spec[c][:,sel],origin='upper',aspect='auto',extent=[f[0]-16,f[-1]+16,.5+1/256,-1/256],cmap='magma',interpolation='nearest')
ax[1].axvspan(start,end,facecolor='none',edgecolor=GOLD,lw=1.2)
ax[1].set_ylim(.5,0);ax[1].set_xticks([start,end]);ax[1].set_yticks([0,.25,.5])
ax[1].tick_params(axis='x',rotation=45,labelsize=6.5)
ax[1].set_xlabel('Frame centre (sample)');ax[1].set_ylabel('Frequency (cycles/sample)');ax[1].set_title('(b) Log-STFT detail',loc='left',fontweight='bold')
cb=fig.colorbar(im,ax=ax[1],fraction=.045,pad=.025);cb.ax.tick_params(labelsize=6);cb.set_label('Log magnitude',fontsize=6.5)
r0,r1=start//64,end//64
im=ax[2].imshow(resh[c,r0-1:r1+2],origin='upper',aspect='auto',extent=[-.5,63.5,r1+1.5,r0-1.5],cmap='RdBu_r',vmin=-3,vmax=3,interpolation='nearest')
ax[2].add_patch(Rectangle((-.5,r0-.5),64,2,facecolor='none',edgecolor=GOLD,lw=1.2))
ax[2].set_xticks([0,32,63]);ax[2].set_yticks([r0-1,r0,r1,r1+1])
ax[2].set_xlabel('Column index');ax[2].set_ylabel('Row index');ax[2].set_title('(c) Reshape detail',loc='left',fontweight='bold')
cb=fig.colorbar(im,ax=ax[2],fraction=.045,pad=.025,extend='both',ticks=[-3,0,3]);cb.ax.tick_params(labelsize=6);cb.set_label('AC RMS units',fontsize=6.5)
save(fig,'Figure05')
np.savez_compressed(R/'verified_plot_arrays.npz',record_ids=ids,raw=raw,normalised=x.numpy(),stft=spec,reshape=resh,**inputs)
report={'record_ids':ids.tolist(),'selection':meta['selection'],'data_matches_original_atlas':True,'input_size':192,
 'preprocessing_source':str(src),'source_sha256':hashlib.sha256(src.read_bytes()).hexdigest(),
 'local_example':{'class':'Manual tapping','record':int(ids[c]),'start':start,'end':end,'reshape_rows':[r0,r1]},
 'no_model_scores_or_predictions_plotted':True,'no_encoder_or_training_run':True,
 'figure04':'192x192 grayscale inputs before channel replication/normalisation; raw waveforms use independent y scales.',
 'figure05':'Source transform crops before resizing; colour is display-only. Reshape colour saturates beyond +/-3 AC RMS units.',
 'style_source':'C:/Users/rong/draw/figures4papers-main/scientific-figure-making/references/api.md'}
(R/'figure_verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2))
