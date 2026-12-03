from pathlib import Path
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import sys,json,time,gc,subprocess,argparse,hashlib,platform
import numpy as np
import pandas as pd
import torch

R=Path(__file__).resolve().parent;P=R.parent
REPO=Path('C:/Users/rong/phi-otdr-dualview-subspace')
sys.path.insert(0,str(REPO/'src'))
from otdr_dualview.data import load_data,support_ids
from otdr_dualview.views import VIEWS,make_images
from otdr_dualview.encoder import load_backbone,encode_images,sha256
from otdr_dualview.model import fit_state,fit_pca,score_features,_validate_features
from otdr_dualview.cli import to_device,environment
sys.path.insert(0,str(P/'photonics_revision_20261125'))
import run_completion as original

DEVICE=torch.device('cuda:1')
CNN='1D-CNN';CLASS='Dual-view classification';FULL='Dual-view classification + unknown';UNKNOWN='Unknown scorer from tokens'
METHODS=[CNN,CLASS,FULL]

def dump(name,value):
    (R/name).write_text(json.dumps(value,indent=2,ensure_ascii=False),encoding='utf-8')

def tensor_bytes(obj):
    if torch.is_tensor(obj):return obj.numel()*obj.element_size()
    if isinstance(obj,dict):return sum(tensor_bytes(x) for x in obj.values())
    if isinstance(obj,(list,tuple)):return sum(tensor_bytes(x) for x in obj)
    return 0

def cleanup():
    gc.collect();torch.cuda.synchronize(DEVICE)
    torch._C._cuda_clearCublasWorkspaces()
    torch.cuda.empty_cache()

def timed(fn,measure_memory=False):
    if measure_memory:
        cleanup();torch.cuda.reset_peak_memory_stats(DEVICE)
    torch.cuda.synchronize(DEVICE)
    before=torch.cuda.memory_allocated(DEVICE)
    start=time.perf_counter();value=fn();torch.cuda.synchronize(DEVICE)
    ms=(time.perf_counter()-start)*1000
    return value,dict(ms=ms,baseline_allocated_bytes=before,
                      peak_allocated_bytes=torch.cuda.max_memory_allocated(DEVICE),
                      peak_reserved_bytes=torch.cuda.max_memory_reserved(DEVICE))

@torch.inference_mode()
def encode_support(backbone,traces):
    features={}
    for view in VIEWS:
        chunks=[]
        for start in range(0,len(traces),24):
            chunks.append(encode_images(backbone,make_images(traces[start:start+24],view,DEVICE)))
        features[view]=torch.cat(chunks)
    return features

@torch.inference_mode()
def fit_class_only(features,labels,seed):
    _validate_features(features)
    state={'classes':list(range(6)),'views':{},'seed':seed,'k':16}
    for vi,view in enumerate(VIEWS):
        state['views'][view]=[]
        for c in range(6):
            support=features[view][np.flatnonzero(labels==c)].reshape(-1,384)
            torch.manual_seed(61000+vi*10000+seed*100+40+c)
            mean,basis=fit_pca(support)
            state['views'][view].append({'mean':mean,'basis':basis})
    return state

@torch.inference_mode()
def classification(features,state):
    _validate_features(features)
    per_view=[]
    for view in VIEWS:
        flat=features[view].reshape(-1,384);values=[]
        for obj in state['views'][view]:
            centered=flat-obj['mean'];r2=centered.square().sum(1)
            if obj['basis'].shape[1]:r2=r2-(centered@obj['basis']).square().sum(1)
            values.append(r2.clamp_min(0).sqrt().reshape(len(features[view]),144).mean(1))
        per_view.append(torch.stack(values,1))
    scores=(per_view[0]+per_view[1]+per_view[0])/3
    return {'class_scores':scores,'prediction':scores.argmin(1)}

@torch.inference_mode()
def unknown_only(features,state):
    flat=features.reshape(-1,384);values=[]
    for obj in state['views']['reshape64']:
        similarity=(flat.half()@obj['memory'].T).max(1).values.float()
        distance=(2-2*similarity).clamp_min(0).sqrt()/obj['memory_scale']
        values.append(distance.reshape(len(features),144).mean(1))
    return torch.stack(values,1).min(1).values

@torch.inference_mode()
def dual_predict(traces,backbone,state,full):
    features={v:encode_images(backbone,make_images(traces,v,DEVICE)) for v in VIEWS}
    return score_features(features,state) if full else classification(features,state)

@torch.inference_mode()
def cnn_predict(traces,model):
    x=torch.from_numpy(np.asarray(traces,np.float32)).to(DEVICE)
    x=original.sup.normalize(x)
    return model(x.unsqueeze(1)).argmax(1)

def checkpoint(seed):
    tag=f'FewShot-1D-CNN_k16_s{seed}_u900_lr0.001.pt'
    folder=P/'photonics_revision_20261125/experiments/supervised' if seed<5 else P/'five_baselines20_20261128_1536/checkpoints'
    return folder/tag

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--seeds',type=int,nargs='+',default=list(range(20)));args=parser.parse_args()
    assert not (R/'preparation_raw.csv').exists(),'Use a fresh output directory; prior runs are preserved.'
    torch.cuda.set_device(DEVICE);torch.set_num_threads(6)
    torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True;torch.backends.cuda.matmul.allow_tf32=False
    config,protocol,traces,labels,splits,paths=load_data(REPO/'local/data.json')
    queries=np.array(traces[splits['validation'][:120]],dtype=np.float32)
    assert len(queries)==120
    support_plan={str(seed):support_ids(protocol,seed,16).tolist() for seed in args.seeds}
    oldproto=json.loads((P/'five_baselines20_20261128_1536/protocol.json').read_text(encoding='utf-8'))
    assert all(ids==oldproto['support_indices'][f'{seed}_16'] for seed,ids in support_plan.items())
    lock=json.loads((P/'five_baselines20_20261128_1536/locks/1D-CNN_k16.json').read_text())
    assert lock['updates']==900 and lock['lr']==.001
    sources=[Path(original.__file__),Path(original.sup.__file__),REPO/'src/otdr_dualview/model.py',
             REPO/'src/otdr_dualview/views.py',REPO/'src/otdr_dualview/encoder.py',R/'protocol.md',R/'benchmark.py']
    hashes={str(p):sha256(p) for p in [*sources,*paths.values(),*[checkpoint(s) for s in args.seeds]]}
    dump('source_hashes.json',hashes)
    dump('run_protocol.json',dict(seeds=args.seeds,K=16,support_indices=support_plan,query_indices=splits['validation'][:120].tolist(),
         preparation_repetitions=3,inference_repetitions=50,inference_warmups=5,batch_sizes=[1,24],
         device=str(DEVICE),gpu=torch.cuda.get_device_name(DEVICE),cpu_threads=6,environment=environment(),
         deterministic_algorithms=True,cudnn_deterministic=True,cudnn_benchmark=False,
         cnn_updates=900,cnn_lr=.001,private_inputs=True))
    started=time.time()
    weights=Path('C:/Users/rong/.cache/torch/hub/checkpoints/dinov2_vits14_pretrain.pth')
    backbone=load_backbone(weights,'cpu')
    archived=np.load(P/'dualview_only_20261129_1713/predictions/validation.npz')
    preparation=[];inference=[];memory=[];sizes=[];checks=[]
    warmed=set()
    for seed in args.seeds:
        ids=np.array(support_plan[str(seed)]);sx=np.array(traces[ids],dtype=np.float32);sy=labels[ids].copy()
        assert set(ids)<=set(splits['train']) and not set(ids).intersection(splits['validation'])
        order=METHODS[seed%3:]+METHODS[:seed%3]
        saved={}
        for method in order:
            if method==CNN:
                backbone.cpu();cleanup()
                fn=lambda:original.train(original.BUILDERS['FewShot-1D-CNN'],sx,sy,np.arange(96),seed,16,.001,900,DEVICE)[0]
            else:
                backbone.to(DEVICE);cleanup()
                @torch.inference_mode()
                def fn():
                    features=encode_support(backbone,sx)
                    return fit_state(features,sy,seed,16) if method==FULL else fit_class_only(features,sy,seed)
            if method not in warmed:
                warm=fn();del warm;cleanup();warmed.add(method)
            for repeat in range(3):
                result,measurement=timed(fn,True)
                preparation.append(dict(seed=seed,method=method,repeat=repeat,**measurement))
                if method==CNN:
                    result.zero_grad(set_to_none=True);result.eval()
                    cpu_result=result.cpu()
                else:cpu_result=to_device(result,'cpu')
                del result
                if repeat<2:del cpu_result
                cleanup()
            saved[method]=cpu_result;del cpu_result
            pd.DataFrame(preparation).to_csv(R/'preparation_raw.csv',index=False)
            print(f'Seed {seed}: {method} preparation complete',flush=True)
        backbone.cpu();cleanup()
        # Replay the trained network against the recorded selected checkpoint.
        original_weights=torch.load(checkpoint(seed),map_location='cpu',weights_only=True)
        state_dict=saved[CNN].state_dict()
        error=max(float((state_dict[k].float()-original_weights[k].float()).abs().max()) for k in state_dict)
        assert error<1e-6,('CNN checkpoint mismatch',seed,error)
        checks.append(dict(seed=seed,check='CNN checkpoint max error',value=error))
        del original_weights,state_dict
        for vi in VIEWS:
            for a,b in zip(saved[CLASS]['views'][vi],saved[FULL]['views'][vi]):
                for key in ['mean','basis']:assert torch.equal(a[key],b[key]),('class/full state',seed,vi,key)
        for method in order:
            if method==CNN:
                backbone.cpu();model=saved[CNN].to(DEVICE);state=None
                run=lambda batch:cnn_predict(batch,model)
                network_bytes=sum(p.numel()*p.element_size() for p in model.parameters())
                buffer_bytes=sum(p.numel()*p.element_size() for p in model.buffers());state_bytes=0
            else:
                backbone.to(DEVICE);state=to_device(saved[method],DEVICE);model=None
                run=lambda batch:dual_predict(batch,backbone,state,method==FULL)
                network_bytes=sum(p.numel()*p.element_size() for p in backbone.parameters())
                buffer_bytes=sum(p.numel()*p.element_size() for p in backbone.buffers());state_bytes=tensor_bytes(state)
            cleanup()
            sizes.append(dict(seed=seed,method=method,network_parameter_bytes=network_bytes,network_buffer_bytes=buffer_bytes,state_bytes=state_bytes))
            if method!=CNN:
                predictions=[]
                for start in range(0,120,24):
                    verify=run(queries[start:start+24]);predictions.extend(verify['prediction'].cpu().tolist())
                    if method==FULL:
                        features=encode_support(backbone,queries[start:start+24])
                        unknown=unknown_only(features['reshape64'],state)
                        assert torch.equal(unknown,verify['unknown_score'])
                        del features,unknown
                    del verify
                different=int(np.count_nonzero(np.array(predictions)!=archived['pca_raw'][seed,4,:120]))
                assert different==0,('dual prediction mismatch',seed,method,different)
                checks.append(dict(seed=seed,check=method+' archived 120 predictions',value=different))
            for batch in [1,24]:
                for _ in range(5):output=run(queries[:batch]);del output
                output,measurement=timed(lambda:run(queries[:batch]),True)
                memory.append(dict(seed=seed,method=method,batch_size=batch,**{k:v for k,v in measurement.items() if k!='ms'}))
                del output
                for repeat in range(50):
                    start=(repeat*batch)%(120-batch+1)
                    output,measurement=timed(lambda:run(queries[start:start+batch]))
                    inference.append(dict(seed=seed,method=method,batch_size=batch,repeat=repeat,query_start=start,ms=measurement['ms']))
                    del output
                if method==FULL:
                    token_features=encode_support(backbone,queries)
                    for _ in range(5):out=unknown_only(token_features['reshape64'][:batch],state);del out
                    for repeat in range(50):
                        start=(repeat*batch)%(120-batch+1)
                        out,timing=timed(lambda:unknown_only(token_features['reshape64'][start:start+batch],state))
                        inference.append(dict(seed=seed,method=UNKNOWN,batch_size=batch,repeat=repeat,query_start=start,ms=timing['ms']))
                        del out
                    del token_features
            if method==CNN:model.cpu();del model
            else:del state;backbone.cpu()
            cleanup()
        del saved
        cleanup()
        for filename,rows in [('inference_raw.csv',inference),('inference_memory.csv',memory),('state_sizes.csv',sizes),('regression.csv',checks)]:
            pd.DataFrame(rows).to_csv(R/filename,index=False)
        print(f'Seed {seed} DONE; elapsed {time.time()-started:.1f}s; GPU allocated {torch.cuda.memory_allocated(DEVICE)} bytes',flush=True)
        assert torch.cuda.memory_allocated(DEVICE)==0,'A previous method remains on GPU.'
    assert all(sha256(Path(path))==digest for path,digest in hashes.items()),'Private input/source changed.'
    dump('completion.json',dict(status='PASS',seeds=args.seeds,seconds=time.time()-started,preparation_runs=len(preparation),
         inference_timing_runs=len(inference),memory_runs=len(memory),source_files_unchanged=True,
         cnn_refits=3*len(args.seeds)+1,target_gradient_updates_dual_view=0,
         target_gradient_updates_per_CNN_fit=900,private_data_uploaded=False))
    print('ALL BENCHMARKS COMPLETE',flush=True)

if __name__=='__main__':main()
