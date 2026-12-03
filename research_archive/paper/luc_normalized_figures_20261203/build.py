from pathlib import Path
import json
R=Path(__file__).resolve().parent
old=R/'base_build_figures.py'
# Reuse the verified exact preprocessing and overview plot; remove its single-class highlight.
prefix=old.read_text(encoding='utf-8').split('# Exact local coordinate illustration')[0]
prefix=prefix.replace("R=Path('C:/Users/rong/paper/luc_signal_views_20261202_1527')",f'R=Path({str(R)!r})')
prefix=prefix.replace('    if i==c:ax.axvspan(start,end,color=GOLD,alpha=.22,lw=0)','')
exec(compile(prefix,str(old),'exec'))

fig,axes=plt.subplots(6,3,figsize=(6.65,8.35),gridspec_kw={'width_ratios':[1.25,1,1]})
fig.subplots_adjust(left=.09,right=.985,top=.945,bottom=.11,wspace=.45,hspace=.72)
frame=np.arange(129)*32
windows=[]
vmax=float(spec.max())
for c,name in enumerate(names):
    a,b,d=axes[c]
    start=int(np.argmax(np.convolve(x[c].numpy()**2,np.ones(128)/128,'valid')))
    end=start+127
    lo=max(0,start-64);hi=min(4095,end+64)
    a.plot(np.arange(lo,hi+1),display[c,lo:hi+1],color=BLUE,lw=.65)
    a.axvspan(start,end,color=GOLD,alpha=.25,lw=0)
    a.set_xlim(lo,hi);a.set_xticks([start,end]);a.set_ylim(0,1);a.set_yticks([0,.5,1])
    a.set_title(f'({chr(97+c)}) {name}',loc='left',fontweight='bold',fontsize=8,pad=3)
    sel=(frame>=max(0,start-128))&(frame<=min(4096,end+128));f=frame[sel]
    im1=b.imshow(spec[c][:,sel],origin='upper',aspect='auto',extent=[f[0]-16,f[-1]+16,.5+1/256,-1/256],cmap='magma',vmin=0,vmax=vmax,interpolation='nearest')
    b.axvspan(start,end,facecolor='none',edgecolor=GOLD,lw=1)
    b.set_ylim(.5,0);b.set_xticks([start,end]);b.set_yticks([0,.25,.5])
    r0,r1=start//64,end//64;ra=max(0,r0-1);rb=min(63,r1+1)
    im2=d.imshow(resh[c,ra:rb+1],origin='upper',aspect='auto',extent=[-.5,63.5,rb+.5,ra-.5],cmap='RdBu_r',vmin=-3,vmax=3,interpolation='nearest')
    segments=[]
    for row in range(r0,r1+1):
        col0=max(start,row*64)-row*64;col1=min(end,row*64+63)-row*64
        d.add_patch(Rectangle((col0-.5,row-.5),col1-col0+1,1,facecolor='none',edgecolor=GOLD,lw=1))
        segments.append([row,col0,col1])
    assert sum(j-k+1 for _,k,j in segments)==128
    picked=np.concatenate([resh[c,row,k:j+1] for row,k,j in segments])
    assert np.array_equal(picked,x[c,start:end+1].numpy())
    d.set_xticks([0,32,63]);d.set_yticks(range(ra,rb+1))
    for q in [a,b,d]:q.tick_params(axis='both',labelsize=6.5,pad=2)
    windows.append({'class':name,'record_id':int(ids[c]),'start':start,'end':end,'reshape_segments_row_col0_col1':segments,'wave_context':[lo,hi]})
for ax,title in zip(axes[0],['Waveform detail','Log-STFT detail','Reshape detail']):
    pos=ax.get_position();fig.text((pos.x0+pos.x1)/2,.985,title,ha='center',va='top',fontweight='bold',fontsize=9)
axes[-1,0].set_xlabel('Sample index',fontsize=7)
axes[-1,1].set_xlabel('Frame centre (sample)',fontsize=7)
axes[-1,2].set_xlabel('Column index',fontsize=7)
fig.text(.012,.52,'Normalised amplitude',rotation=90,va='center',fontsize=7)
fig.text(.392,.52,'Frequency (cycles/sample)',rotation=90,va='center',fontsize=7)
fig.text(.725,.52,'Row index',rotation=90,va='center',fontsize=7)
for left,im,label,ticks,extend in [(.43,im1,'Log magnitude',[0,round(vmax/2,1),round(vmax,1)],'neither'),(.78,im2,'AC RMS units',[-3,0,3],'both')]:
    ca=fig.add_axes([left,.045,.18,.012]);cb=fig.colorbar(im,cax=ca,orientation='horizontal',ticks=ticks,extend=extend)
    cb.ax.tick_params(labelsize=6.5,pad=2);cb.set_label(label,fontsize=7,labelpad=2)
save(fig,'Figure05')
(R/'windows.json').write_text(json.dumps(windows,indent=2),encoding='utf-8')
previous=json.loads(Path('C:/Users/rong/paper/luc_six_local_20261202/windows.json').read_text(encoding='utf-8'))
assert windows==previous
np.savez_compressed(R/'display_verification_private.npz',record_ids=ids,display=display,minimum=minimum,span=span)
report={'display_formula':'(raw - whole_trace_min) / (whole_trace_max - whole_trace_min)',
        'figure04_y_limits':[0,1],'figure05_y_limits':[0,1],
        'same_full_trace_scale_for_local_crops':True,'local_windows_unchanged':True,
        'model_preprocessing_unchanged':True,'no_training_or_evaluation':True,
        'minima':display.min(axis=1).tolist(),'maxima':display.max(axis=1).tolist()}
(R/'figure_verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report))
