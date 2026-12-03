"""Private inference optimization pilot. Model/data unchanged; no publication."""
import os
os.environ['OMP_NUM_THREADS']='6';os.environ['MKL_NUM_THREADS']='6';os.environ['OPENBLAS_NUM_THREADS']='6'
from pathlib import Path
import sys,json,time,hashlib,gc,threading,argparse
R=Path(__file__).resolve().parent
sys.path.insert(0,'C:/Users/rong/luc-dino-phi-otdr/src')
import numpy as np
import torch,psutil
from threadpoolctl import threadpool_limits
from luc_dino.encoder import load_backbone,encode_images
from luc_dino.views import make_images,VIEWS
from luc_dino.model import fit_state
from luc_dino.data import support_ids
torch.set_num_threads(6);torch.set_num_interop_threads(1);threadpool_limits(6)
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.benchmark=False
WEIGHT=Path('C:/Users/rong/.cache/huggingface/hub/models--timm--vit_small_patch16_dinov3.lvd1689m/snapshots/3bf4720a82ec2066db88137180ff1f83a675cef0/model.safetensors')
def dump(n,x):(R/n).write_text(json.dumps(x,indent=2),encoding='utf-8')
def data():
    cfg=json.loads(Path('C:/Users/rong/phi-otdr-dualview-subspace/local/data.json').read_text(encoding='utf-8'))
    x=np.load(cfg['traces'],mmap_mode='r');y=np.load(cfg['labels']);sp=np.load(cfg['split'])
    qi=np.concatenate([sp['validation'][y[sp['validation']]==c][:20] for c in range(6)])
    return x,y,sp,qi
def sync(device):
    if device!='cpu':torch.cuda.synchronize(device)
@torch.inference_mode()
def loop_score(f,states):
    values=[]
    for v in VIEWS:
        z=f[v].reshape(-1,384);cols=[]
        for obj in states['views'][v]:
            a=z-obj['mean'];u=obj['basis']
            cols.append((a.square().sum(1)-(a@u).square().sum(1)).clamp_min(0).sqrt().reshape(len(f[v]),144).mean(1))
        values.append(torch.stack(cols,1))
    return (2*values[0]+values[1])/3
def pack(states):
    means=torch.stack([o['mean'] for v in VIEWS for o in states['views'][v]])
    bases=[o['basis'] for v in VIEWS for o in states['views'][v]]
    rank=max(u.shape[1] for u in bases)
    bases=torch.stack([torch.nn.functional.pad(u,(0,rank-u.shape[1])) for u in bases])
    return means,bases
@torch.inference_mode()
def vector_score(f,packed):
    means,bases=packed
    z=torch.stack([f[v].reshape(-1,384) for v in VIEWS])[:,None].expand(-1,6,-1,-1).reshape(12,-1,384)
    a=z-means[:,None]
    residual=(a.square().sum(-1)-torch.bmm(a,bases).square().sum(-1)).clamp_min(0).sqrt()
    sc=residual.reshape(2,6,-1,144).mean(-1).permute(0,2,1)
    return (2*sc[0]+sc[1])/3
@torch.inference_mode()
def features(model,traces,device,fused=False):
    images={v:make_images(traces,v,device) for v in VIEWS}
    if fused:
        z=encode_images(model,torch.cat(list(images.values())));n=len(traces)
        return {VIEWS[0]:z[:n],VIEWS[1]:z[n:]}
    return {v:encode_images(model,im) for v,im in images.items()}
@torch.inference_mode()
def get_state(model,x,y,sp,device,seed=0):
    ids=support_ids(y,sp['train'],seed,16)
    ff={v:[] for v in VIEWS}
    for i in range(0,96,24):
        f=features(model,np.array(x[ids[i:i+24]]),device)
        for v in VIEWS:ff[v].append(f[v])
    return fit_state({v:torch.cat(ff[v]) for v in VIEWS},y[ids],seed,16)
def measure(fn,device,reps=40):
    for i in range(5):fn(i%12)
    sync(device);gc.collect()
    proc=psutil.Process();base=proc.memory_info().rss;peak=[base];stop=threading.Event()
    def watch():
        while not stop.wait(.005):peak[0]=max(peak[0],proc.memory_info().rss)
    thread=threading.Thread(target=watch,daemon=True);thread.start()
    if device!='cpu':torch.cuda.reset_peak_memory_stats(device)
    times=[]
    for i in range(reps):
        sync(device);t=time.perf_counter();fn(i%12);sync(device);times.append(time.perf_counter()-t)
    peak[0]=max(peak[0],proc.memory_info().rss);stop.set();thread.join()
    result={'mean_ms':float(np.mean(times)*1000),'median_ms':float(np.median(times)*1000),'p95_ms':float(np.percentile(times,95)*1000),'times_ms':(np.array(times)*1000).tolist(),'process_RSS_peak_MiB':peak[0]/2**20,'process_RSS_start_MiB':base/2**20}
    if device!='cpu':result['cuda_allocated_peak_MiB']=torch.cuda.max_memory_allocated(device)/2**20
    return result
def digest(m):
    h=hashlib.sha256()
    for p in m.parameters():h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
@torch.inference_mode()
def run(device):
    x,y,sp,qi=data();qx=np.array(x[qi]);model=load_backbone(WEIGHT,device);before=digest(model)
    state=get_state(model,x,y,sp,device);packed=pack(state)
    # Fixed fitting state within device isolates inference implementation changes.
    torch.save(state,R/('state_cpu_private.pt' if device=='cpu' else 'state_gpu_private.pt'))
    sample=np.arange(0,120,10) # two query traces per class for timing, 120 for agreement
    tx=qx[sample]
    reference=np.concatenate([loop_score(features(model,qx[i:i+1],device),state).cpu().numpy() for i in range(120)])
    np.save(R/('reference_cpu_private.npy' if device=='cpu' else 'reference_gpu_private.npy'),reference)
    configs=[(t,False,False) for t in [1,2,4,6,8]] if device=='cpu' else [(6,False,False)]
    # Add combinations at each CPU thread count; GPU one fixed host-thread condition.
    configs += [(t,f,v) for t in ([1,2,4,6,8] if device=='cpu' else [6]) for f,v in [(True,False),(False,True),(True,True)]]
    rows=[]
    for threads,fused,vector in configs:
        torch.set_num_threads(threads);threadpool_limits(threads)
        score=(lambda f:vector_score(f,packed)) if vector else (lambda f:loop_score(f,state))
        def predict(xx):return score(features(model,xx,device,fused)).cpu().numpy()
        times=measure(lambda i:predict(tx[i:i+1]),device)
        got=np.concatenate([predict(qx[i:i+1]) for i in range(120)])
        row={'threads':threads,'fused_views':fused,'vector_score':vector,**times,'prediction_agreements':int((got.argmin(1)==reference.argmin(1)).sum()),'query_count':120,'max_score_abs_error':float(abs(got-reference).max())}
        rows.append(row);dump(('cpu' if device=='cpu' else 'gpu')+'_rows.json',rows)
        print(device,threads,fused,vector,round(times['median_ms'],3),'ms',row['prediction_agreements'],'/120',flush=True)
    # Component profile with explicit boundaries; synchronization overhead means not additive to end-to-end.
    torch.set_num_threads(6);threadpool_limits(6)
    ims={v:make_images(tx[:1],v,device) for v in VIEWS};ff={v:encode_images(model,ims[v]) for v in VIEWS}
    comp={
      'two_view_preprocess':measure(lambda i:[make_images(tx[i:i+1],v,device) for v in VIEWS],device),
      'encoder_two_calls':measure(lambda i:[encode_images(model,ims[v]) for v in VIEWS],device),
      'encoder_batch2':measure(lambda i:encode_images(model,torch.cat(list(ims.values()))),device),
      'score_loop':measure(lambda i:loop_score(ff,state).cpu().numpy(),device),
      'score_vector':measure(lambda i:vector_score(ff,packed).cpu().numpy(),device)}
    dump(('cpu' if device=='cpu' else 'gpu')+'_components.json',comp)
    assert digest(model)==before and all(p.grad is None for p in model.parameters())
    dump(('cpu' if device=='cpu' else 'gpu')+'_checks.json',{'weights_unchanged':True,'no_gradients':True,'device':device,'queries':qi.tolist(),'timing_queries':qi[sample].tolist(),'torch':torch.__version__,'state_fixed_within_device':True,'cross_device_state_equivalence_claimed':False})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',required=True);a=p.parse_args();run(a.device)
