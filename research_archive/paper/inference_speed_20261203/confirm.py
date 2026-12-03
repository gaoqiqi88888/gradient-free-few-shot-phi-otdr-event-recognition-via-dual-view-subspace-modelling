"""Interleaved confirmation on 600 balanced validation traces, same fitted state."""
from pathlib import Path
import sys,json,time,types,argparse
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R/'runtime'))
import test_speed as b
import torch,numpy as np
from threadpoolctl import threadpool_limits
from luc_dino.encoder import load_backbone,encode_images
from luc_dino.views import make_images,VIEWS
@torch.inference_mode()
def run(device):
    torch.set_num_threads(6);threadpool_limits(6)
    if device!='cpu':torch.cuda.set_device(device)
    x,y,sp,_=b.data();qi=np.concatenate([sp['validation'][y[sp['validation']]==c][:100] for c in range(6)])
    qx=np.array(x[qi]);key='cpu' if device=='cpu' else 'gpu'
    state=torch.load(R/f'state_{key}_private.pt',map_location=device,weights_only=True);packed=b.pack(state)
    model=load_backbone(b.WEIGHT,device);digest=b.digest(model)
    def native(xx):return b.loop_score(b.features(model,xx,device),state).cpu().numpy()
    def fused(xx):return b.vector_score(b.features(model,xx,device,True),packed).cpu().numpy()
    variants={'baseline':(native,6),'fused_vector':(fused,8 if device=='cpu' else 6)}
    if device=='cpu':
        import openvino as ov
        core=ov.Core();compiled=core.compile_model(str(R/'encoder_private.xml'),'CPU',{'INFERENCE_PRECISION_HINT':'f32','PERFORMANCE_HINT':'LATENCY','INFERENCE_NUM_THREADS':6,'NUM_STREAMS':1})
        def optimized(xx):
            im=torch.cat([make_images(xx,v,'cpu') for v in VIEWS]).numpy()
            z=torch.from_numpy(np.array(compiled(im)[0],copy=True))
            return b.vector_score({VIEWS[0]:z[:1],VIEWS[1]:z[1:]},packed).numpy()
        variants['OpenVINO_FP32']=(optimized,6)
    else:
        gm=load_backbone(b.WEIGHT,device);gd=b.digest(gm)
        rope=gm.rope.get_embed(shape=(12,12)).detach()
        def fixed(self,shape=None,dtype=None):
            if shape is not None:assert tuple(shape)==(12,12)
            return rope if dtype is None else rope.to(dtype=dtype)
        gm.rope.get_embed=types.MethodType(fixed,gm.rope)
        static=torch.cat([make_images(qx[:1],v,device) for v in VIEWS])
        stream=torch.cuda.Stream(device=device);stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            for _ in range(5):
                z=encode_images(gm,static);out=b.vector_score({VIEWS[0]:z[:1],VIEWS[1]:z[1:]},packed)
        torch.cuda.current_stream(device).wait_stream(stream)
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=stream):
            z=encode_images(gm,static);out=b.vector_score({VIEWS[0]:z[:1],VIEWS[1]:z[1:]},packed)
        def optimized(xx):
            static.copy_(torch.cat([make_images(xx,v,device) for v in VIEWS]));graph.replay();return out.cpu().numpy()
        variants['CUDA_Graph']=(optimized,6)
    times={n:[] for n in variants};names=list(variants)
    # Rotate order across three rounds; timing includes CPU score return.
    for rnd in range(3):
        for name in names[rnd:]+names[:rnd]:
            fn,threads=variants[name];torch.set_num_threads(threads);threadpool_limits(threads)
            rec=b.measure(lambda i:fn(qx[(i//2)*100+(i%2)*10:(i//2)*100+(i%2)*10+1]),device,reps=40)
            times[name].append(rec)
            print(key,'round',rnd,name,round(rec['median_ms'],3),'ms',flush=True)
    scores={}
    for name,(fn,threads) in variants.items():
        torch.set_num_threads(threads);threadpool_limits(threads)
        scores[name]=np.concatenate([fn(qx[i:i+1]) for i in range(len(qx))])
        print(key,name,'checked600',flush=True)
    reference=scores['baseline'];checks={}
    for name,sc in scores.items():
        agree=sc.argmin(1)==reference.argmin(1)
        checks[name]={'prediction_agreements':int(agree.sum()),'queries':len(qi),'per_class_agreements':[int(agree[i*100:(i+1)*100].sum()) for i in range(6)],'max_score_abs_error':float(abs(sc-reference).max()),'mean_score_abs_error':float(abs(sc-reference).mean())}
    assert b.digest(model)==digest and all(p.grad is None for p in model.parameters())
    if device!='cpu':assert b.digest(gm)==gd and all(p.grad is None for p in gm.parameters())
    result={'device':device,'times':times,'checks':checks,'queries':qi.tolist(),'weights_unchanged':True,'no_gradient_updates':True,'same_support_state':True,'rounds':3,'latency_summary':{n:{'round_median_mean_ms':float(np.mean([r['median_ms'] for r in rr])),'round_median_sd_ms':float(np.std([r['median_ms'] for r in rr],ddof=1)),'all_samples_mean_ms':float(np.mean([t for r in rr for t in r['times_ms']]))} for n,rr in times.items()}}
    b.dump(f'{key}_confirmation.json',result);np.savez_compressed(R/f'{key}_600_scores_private.npz',**scores,query_ids=qi)
    print(json.dumps({'device':device,'latency':result['latency_summary'],'checks':checks}),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',required=True);a=p.parse_args();run(a.device)
