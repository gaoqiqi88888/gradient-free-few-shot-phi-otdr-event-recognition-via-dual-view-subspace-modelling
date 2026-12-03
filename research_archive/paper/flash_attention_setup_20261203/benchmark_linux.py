"""Paired native SDPA backend benchmark on private OTDR validation data."""
import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='6'
from pathlib import Path
import sys,json,time,types,hashlib,gc
from contextlib import nullcontext
import numpy as np
import torch
from torch.nn.attention import sdpa_kernel,SDPBackend
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,'/mnt/c/Users/rong/luc-dino-phi-otdr/src')
from luc_dino.encoder import load_backbone,encode_images
from luc_dino.views import make_images,VIEWS
from luc_dino.model import fit_state
from luc_dino.data import support_ids
torch.set_num_threads(6);torch.set_num_interop_threads(1);threadpool_limits(6)
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.benchmark=False
D='cuda:1'
WEIGHT=Path('/mnt/c/Users/rong/.cache/huggingface/hub/models--timm--vit_small_patch16_dinov3.lvd1689m/snapshots/3bf4720a82ec2066db88137180ff1f83a675cef0/model.safetensors')
def save(n,v):(ROOT/n).write_text(json.dumps(v,indent=2,ensure_ascii=False),encoding='utf-8')
def ctx(name):return nullcontext() if name=='default' else sdpa_kernel({'flash':SDPBackend.FLASH_ATTENTION,'efficient':SDPBackend.EFFICIENT_ATTENTION}[name])
def path(p):return Path('/mnt/'+p[0].lower()+p[2:].replace('\\','/'))
def digest(m):
    h=hashlib.sha256()
    for p in m.parameters():h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def ims(xx):return torch.cat([make_images(xx,v,D) for v in VIEWS])
def pack(s):
    mm=torch.stack([o['mean'] for v in VIEWS for o in s['views'][v]])
    bb=[o['basis'] for v in VIEWS for o in s['views'][v]];r=max(b.shape[1] for b in bb)
    return mm,torch.stack([torch.nn.functional.pad(b,(0,r-b.shape[1])) for b in bb])
def score(z,packed):
    means,bases=packed;n=z.shape[0]//2
    a=z.reshape(2,n*144,384)[:,None].expand(-1,6,-1,-1).reshape(12,n*144,384)-means[:,None]
    r=(a.square().sum(-1)-torch.bmm(a,bases).square().sum(-1)).clamp_min(0).sqrt()
    r=r.reshape(2,6,n,144).mean(-1).permute(0,2,1)
    return (2*r[0]+r[1])/3
def fit(m,x,y,sp,seed,backend):
    ids=support_ids(y,sp['train'],seed,16);ff={v:[] for v in VIEWS}
    with ctx(backend):
        for i in range(0,96,24):
            xx=np.array(x[ids[i:i+24]])
            for v in VIEWS:ff[v].append(encode_images(m,make_images(xx,v,D)))
    return fit_state({v:torch.cat(ff[v]) for v in VIEWS},y[ids],seed,16),ids
def capture(m,xx,packed,backend):
    static=ims(xx);stream=torch.cuda.Stream(device=D)
    stream.wait_stream(torch.cuda.current_stream(D))
    with ctx(backend):
        with torch.cuda.stream(stream):
            for _ in range(5):out=score(encode_images(m,static),packed)
        torch.cuda.current_stream(D).wait_stream(stream)
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=stream):out=score(encode_images(m,static),packed)
    torch.cuda.synchronize(D)
    def pred(xx):
        static.copy_(ims(xx));graph.replay();return out.cpu().numpy().copy()
    pred.keepalive=(m,packed,static,out,graph,m.rope.get_embed)
    return pred
def eager(m,packed,backend):
    def pred(xx):
        with ctx(backend):return score(encode_images(m,ims(xx)),packed).cpu().numpy().copy()
    return pred
def metrics(y,p):
    cm=np.bincount(y*6+p,minlength=36).reshape(6,6);tp=np.diag(cm)
    return {'accuracy_percent':float(100*tp.sum()/len(y)),
      'macro_f1_percent':float((200*tp/np.maximum(cm.sum(0)+cm.sum(1),1)).mean()),
      'per_class_recall_percent':(100*tp/cm.sum(1)).tolist(),'confusion_matrix':cm.tolist()}
def timing(fn,xx):
    for i in range(10):fn(xx[i%12:i%12+1])
    torch.cuda.synchronize(D);tt=[]
    for i in range(120):
        torch.cuda.synchronize(D);start=time.perf_counter()
        fn(xx[i%12:i%12+1]);torch.cuda.synchronize(D);tt.append(1000*(time.perf_counter()-start))
    return {'median_ms':float(np.median(tt)),'mean_ms':float(np.mean(tt)),'p95_ms':float(np.percentile(tt,95)),'times_ms':tt}

@torch.inference_mode()
def main():
    torch.cuda.set_device(D)
    cfg=json.loads(Path('/mnt/c/Users/rong/phi-otdr-dualview-subspace/local/data.json').read_text())
    x=np.load(path(cfg['traces']),mmap_mode='r');y=np.load(path(cfg['labels']));sp=np.load(path(cfg['split']))
    qi=sp['validation'];qx=np.array(x[qi]);qy=y[qi]
    tid=np.concatenate([np.flatnonzero(qy==c)[:2] for c in range(6)]);tx=qx[tid]
    m=load_backbone(WEIGHT,D);before=digest(m)
    rope=m.rope.get_embed(shape=(12,12)).detach()
    def fixed(self,shape=None,dtype=None):
        assert shape is None or tuple(shape)==(12,12)
        return rope if dtype is None else rope.to(dtype=dtype)
    m.rope.get_embed=types.MethodType(fixed,m.rope)
    kernels={}
    for backend in ['default','efficient','flash']:
        with ctx(backend),torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
            encode_images(m,ims(qx[:1]))
        kernels[backend]=[e.key for e in prof.key_averages() if 'attention' in e.key]
    assert any('_scaled_dot_product_flash_attention' in k for k in kernels['flash'])
    save('linux_protocol.json',{'torch':torch.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(D),
      'kernels':kernels,'K':16,'support_seeds':[0,1,2],'queries':len(qi),'split':'validation',
      'image_size':192,'luc_gamma':.25,'luc_blocks':[9,10,11,12],'fusion':[2,1],'threads':6,
      'weights_before':before,'baseline':'same WSL process forced efficient SDPA',
      'timing':'raw RAM signal to CPU scores; single signal, two views together; excludes load/fit/warmup',
      'support_fit':'each backend separately, same support IDs and PCA RNG; batch24 separate views'})
    rows=[];preds={};fn_timing=[];cross=[]
    for seed in range(3):
        efficient_state=None
        for backend in ['efficient','flash']:
            state,ids=fit(m,x,y,sp,seed,backend);packed=pack(state)
            if backend=='efficient':efficient_state=packed
            fn=capture(m,qx[:1],packed,backend)
            got=[]
            for i in range(len(qi)):
                got.append(fn(qx[i:i+1]))
                if (i+1)%2000==0:print(seed,backend,'queries',i+1,flush=True)
            scores=np.concatenate(got);pr=scores.argmin(1)
            preds[(seed,backend)]=pr
            np.savez_compressed(ROOT/f'private_linux_{backend}_seed{seed}.npz',scores=scores,predictions=pr,labels=qy,query_ids=qi,support_ids=ids)
            row={'seed':seed,'backend':backend,**metrics(qy,pr)}
            if backend=='flash':row['agreement_with_efficient']=int((pr==preds[(seed,'efficient')]).sum())
            rows.append(row);save('linux_results.json',rows);print('RESULT',row,flush=True)
            if seed==0:
                ef=eager(m,packed,backend)
                # Ensure graph timing path matches eager on six-class subset.
                ck=np.concatenate([ef(qx[i:i+1]) for i in tid])
                assert np.array_equal(ck.argmin(1),pr[tid])
                fn_timing.extend([(backend+'_graph',fn),(backend+'_eager',ef)])
                if backend=='flash':
                    # Isolate inference-kernel change from support refitting.
                    shared=capture(m,qx[:1],efficient_state,'flash')
                    ss=np.concatenate([shared(qx[i:i+1]) for i in range(len(qi))])
                    ref=np.load(ROOT/'private_linux_efficient_seed0.npz')['scores']
                    cross.append({'seed':0,'fixed_efficient_support_state':True,'agreement':int((ss.argmin(1)==ref.argmin(1)).sum()),
                      'count':len(qi),'max_score_abs_difference':float(abs(ss-ref).max()),**metrics(qy,ss.argmin(1))})
                    save('linux_shared_state_check.json',cross)
            del state;gc.collect()
    times=[]
    for r in range(3):
        order=fn_timing[r:]+fn_timing[:r]
        for name,fn in order:
            row={'name':name,'round':r,**timing(fn,tx)}
            times.append(row);save('linux_timings.json',times)
            print('TIME',name,r,row['median_ms'],flush=True)
    after=digest(m);assert before==after and all(p.grad is None for p in m.parameters())
    save('linux_checks.json',{'weights_unchanged':True,'no_gradients':True,'evaluations':len(rows),'complete':True,'weights_after':after})
    print('DONE',flush=True)

if __name__=='__main__':
    try:main()
    except Exception as e:
        import traceback
        save('linux_error.json',{'error':str(e),'traceback':traceback.format_exc()});raise
