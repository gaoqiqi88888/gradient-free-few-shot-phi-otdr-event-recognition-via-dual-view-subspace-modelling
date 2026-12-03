"""Private paired resolution / GPU kernel pilot; no neural training."""
import sys,os
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,'C:/Users/rong/paper/inference_speed_20261203')
import test_speed as b
import torch,numpy as np,json,time,types,gc
from contextlib import nullcontext
from torch.nn import functional as F
from torch.nn.attention import sdpa_kernel,SDPBackend
from luc_dino.encoder import load_backbone,encode_images
from luc_dino.views import VIEWS,make_images
from luc_dino.model import fit_pca,SHOTS
from luc_dino.data import support_ids
DEVICE='cuda:1'

def save(name,obj):
    (ROOT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')

@torch.inference_mode()
def images(traces,view,size):
    x=torch.from_numpy(np.asarray(traces,dtype=np.float32)).to(DEVICE)
    x=x-x.mean(1,keepdim=True)
    x=x/x.square().mean(1,keepdim=True).sqrt().clamp_min(1e-6)
    if view=='log_stft':
        pixels=torch.log1p(torch.stft(x,128,hop_length=32,win_length=128,
          window=torch.hann_window(128,device=DEVICE),center=True,return_complex=True).abs())
    else:pixels=x.reshape(-1,64,64)
    pixels=F.interpolate(pixels[:,None],size=(size,size),mode='bilinear',align_corners=False)[:,0]
    flat=pixels.flatten(1)
    pixels=(((pixels-flat.mean(1)[:,None,None])/flat.std(1).clamp_min(1e-6)[:,None,None]).clamp(-3,3)+3)/6
    pixels=pixels[:,None].repeat(1,3,1,1)
    mean=torch.tensor([.485,.456,.406],device=DEVICE).view(1,3,1,1)
    std=torch.tensor([.229,.224,.225],device=DEVICE).view(1,3,1,1)
    return (pixels-mean)/std

def im_pair(xx,size):return torch.cat([images(xx,v,size) for v in VIEWS])

@torch.inference_mode()
def score(z,packed):
    means,bases=packed
    n=z.shape[0]//2;p=z.shape[1]
    a=z.reshape(2,n*p,384)[:,None].expand(-1,6,-1,-1).reshape(12,n*p,384)-means[:,None]
    r=(a.square().sum(-1)-torch.bmm(a,bases).square().sum(-1)).clamp_min(0).sqrt()
    r=r.reshape(2,6,n,p).mean(-1).permute(0,2,1)
    return (2*r[0]+r[1])/3

@torch.inference_mode()
def fit(model,x,y,sp,size,seed):
    ids=support_ids(y,sp['train'],seed,16);ff={v:[] for v in VIEWS}
    # Preserve original separate-view, batch24 support extraction at size192.
    for start in range(0,96,24):
        xx=np.array(x[ids[start:start+24]])
        for v in VIEWS:ff[v].append(encode_images(model,images(xx,v,size)))
    ff={v:torch.cat(ff[v]) for v in VIEWS}
    state={'views':{},'seed':seed,'k':16}
    for vi,v in enumerate(VIEWS):
        state['views'][v]=[]
        for c in range(6):
            torch.manual_seed(61000+vi*10000+seed*100+SHOTS.index(16)*10+c)
            mean,basis=fit_pca(ff[v][np.flatnonzero(y[ids]==c)].reshape(-1,384))
            state['views'][v].append({'mean':mean,'basis':basis})
    return state,ids

def backend_context(name):
    if name=='default':return nullcontext()
    return sdpa_kernel({'efficient':SDPBackend.EFFICIENT_ATTENTION,'cudnn':SDPBackend.CUDNN_ATTENTION}[name])

@torch.inference_mode()
def capture(model,xx,size,packed,backend='default'):
    static=im_pair(xx,size)
    stream=torch.cuda.Stream(device=DEVICE);stream.wait_stream(torch.cuda.current_stream(DEVICE))
    with backend_context(backend):
        with torch.cuda.stream(stream):
            for _ in range(5):out=score(encode_images(model,static),packed)
        torch.cuda.current_stream(DEVICE).wait_stream(stream)
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=stream):
            out=score(encode_images(model,static),packed)
    torch.cuda.synchronize(DEVICE)
    def predict(xx):
        static.copy_(im_pair(xx,size));graph.replay();return out.cpu().numpy().copy()
    predict.keepalive=(packed,model,model.rope.get_embed,static,out,graph)
    return predict

def metrics(y,p):
    cm=np.bincount(y*6+p,minlength=36).reshape(6,6)
    tp=np.diag(cm);rec=tp/np.maximum(cm.sum(1),1);pre=tp/np.maximum(cm.sum(0),1)
    f1=2*tp/np.maximum(cm.sum(0)+cm.sum(1),1)
    return {'accuracy_percent':float(100*tp.sum()/len(y)),'macro_f1_percent':float(100*f1.mean()),
       'balanced_accuracy_percent':float(100*rec.mean()),'per_class_recall_percent':(100*rec).tolist(),
       'per_class_f1_percent':(100*f1).tolist(),'confusion_matrix':cm.tolist()}

@torch.inference_mode()
def main():
    torch.cuda.set_device(DEVICE)
    x,y,sp,_=b.data();qi=sp['validation'];qx=np.array(x[qi]);qy=y[qi]
    ti=np.concatenate([np.flatnonzero(qy==c)[:2] for c in range(6)]);tx=qx[ti]
    model=load_backbone(b.WEIGHT,DEVICE);before=b.digest(model)
    native_rope=model.rope.get_embed
    assert all(torch.equal(images(qx[:2],v,192),make_images(qx[:2],v,DEVICE)) for v in VIEWS)
    # Identify actual default SDPA kernel for this installed Windows build.
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
        encode_images(model,im_pair(qx[:1],192))
    kernels=[e.key for e in prof.key_averages() if 'attention' in e.key]
    save('protocol.json',{'sizes':[192,160,128],'support_seeds':[0,1,2],'K':16,
      'validation_count':len(qi),'validation_class_counts':np.bincount(qy,minlength=6).tolist(),
      'support_extraction_batch':24,'evaluation_batch_signals':1,'gpu':'RTX4090 cuda:1','cpu_threads':6,
      'backbone':'DINOv3-S/16','luc_blocks':[9,10,11,12],'gamma':.25,'fusion':[2,1],
      'readout':'mean last four raw patch states, L2, fp16 cache convention',
      'default_attention_kernels':kernels,'fused_attention_all_blocks':all(bl.attn.fused_attn for bl in model.blocks),
      'flash_available':torch.backends.cuda.is_flash_attention_available(),'weights_before':before,
      'size192_preprocessing_exact':True,'latency':'raw RAM trace through preprocessing, graph encoder and score to CPU; warm, excludes fit/load/capture',
      'test_partition_used':False,'no_training':True})
    print('Default kernels:',kernels,flush=True)
    rows=[];kernel_rows=[];timing_predictors=[]
    for size in [192,160,128]:
        grid=size//16;rope=native_rope(shape=(grid,grid)).detach()
        def fixed(self,shape=None,dtype=None,rope=rope,grid=grid):
            if shape is not None and tuple(shape)!=(grid,grid):raise ValueError('Wrong grid')
            return rope if dtype is None else rope.to(dtype=dtype)
        model.rope.get_embed=types.MethodType(fixed,model.rope)
        for seed in range(3):
            state,ids=fit(model,x,y,sp,size,seed);packed=b.pack(state)
            if size==192 and seed==0:
                old=torch.load(b.R/'state_gpu_private.pt',map_location=DEVICE,weights_only=True)
                err=max(float((a-c).abs().max()) for a,c in zip(packed,b.pack(old)))
                save('baseline_state_check.json',{'packed_max_abs_difference':err})
            predict=capture(model,qx[:1],size,packed)
            scores=[];start=time.perf_counter()
            for i in range(len(qi)):
                scores.append(predict(qx[i:i+1]))
                if (i+1)%1500==0:print(size,seed,'evaluated',i+1,flush=True)
            scores=np.concatenate(scores);pred=scores.argmin(1)
            np.savez_compressed(ROOT/f'private_predictions_{size}_seed{seed}.npz',query_ids=qi,labels=qy,scores=scores,predictions=pred,support_ids=ids)
            row={'size':size,'patch_tokens':grid*grid,'support_seed':seed,**metrics(qy,pred),'evaluation_seconds':time.perf_counter()-start}
            rows.append(row);save('results.json',rows)
            print('RESULT',size,seed,'accuracy',round(row['accuracy_percent'],4),'F1',round(row['macro_f1_percent'],4),flush=True)
            if seed==0:
                timing_predictors.append((str(size)+'_default',predict))
                if size==192:
                    for backend in ['efficient','cudnn']:
                        try:
                            kp=capture(model,qx[:1],size,packed,backend)
                            ks=np.concatenate([kp(qx[i:i+1]) for i in range(len(qi))]);pr=ks.argmin(1)
                            kr={'backend':backend,**metrics(qy,pr),'prediction_agreement':int((pr==pred).sum()),'count':len(qi),'max_score_abs_difference':float(np.abs(ks-scores).max())}
                            kernel_rows.append(kr);timing_predictors.append(('192_'+backend,kp))
                            np.savez_compressed(ROOT/f'private_kernel_{backend}.npz',query_ids=qi,scores=ks,predictions=pr)
                            print('KERNEL',backend,kr,flush=True)
                        except Exception as e:
                            import traceback
                            kernel_rows.append({'backend':backend,'error':str(e),'traceback':traceback.format_exc()})
                            print('KERNEL FAILED',backend,str(e),flush=True)
                    save('kernel_results.json',kernel_rows)
            else:del predict
            del state,packed;gc.collect()
    timings=[]
    for round_id in range(3):
        order=timing_predictors[round_id:]+timing_predictors[:round_id]
        for name,predict in order:
            result=b.measure(lambda i:predict(tx[i:i+1]),DEVICE,reps=120)
            timings.append({'name':name,'round':round_id,**result});save('timings.json',timings)
            print('TIMING',round_id,name,round(result['median_ms'],4),flush=True)
    after=b.digest(model)
    save('checks.json',{'weights_unchanged':before==after,'no_gradients':all(p.grad is None for p in model.parameters()),'weights_after':after,'all_validation_evaluations_complete':len(rows)==9,'private_data_not_published':True})
    assert before==after and all(p.grad is None for p in model.parameters())
    print('DONE',flush=True)

if __name__=='__main__':main()
