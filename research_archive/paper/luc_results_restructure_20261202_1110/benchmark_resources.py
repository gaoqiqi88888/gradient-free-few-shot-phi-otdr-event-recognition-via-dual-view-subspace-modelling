from pathlib import Path
import os,sys,importlib.util,json,time,gc
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
sys.dont_write_bytecode=True
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
R=Path(__file__).resolve().parent;O=R/'resources';O.mkdir(exist_ok=True)
def load(name,path):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
s=load('study',R.parent/'dinov3_update_mechanism_20261201/run_study.py');b=s.b;D=b.D
old=load('oldbench',R.parent/'matched_resources_20261129_v2/benchmark.py')
torch.cuda.set_device(D);torch.set_num_threads(6);b.threadpool_limits(6)
torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.backends.cuda.matmul.allow_tf32=False
def dump(n,x):(O/n).write_text(json.dumps(x,indent=2),encoding='utf-8')
def clean():gc.collect();torch.cuda.synchronize(D);torch._C._cuda_clearCublasWorkspaces();torch.cuda.empty_cache()
def timed(fn,memory=False):
    if memory:clean();torch.cuda.reset_peak_memory_stats(D)
    baseline=torch.cuda.memory_allocated(D);torch.cuda.synchronize(D);t=time.perf_counter();v=fn();torch.cuda.synchronize(D)
    return v,dict(seconds=time.perf_counter()-t,baseline_bytes=baseline,peak_bytes=torch.cuda.max_memory_allocated(D),reserved_bytes=torch.cuda.max_memory_reserved(D))
def backbone():
    m=b.timm.create_model('vit_small_patch16_dinov3',pretrained=False,num_classes=0,img_size=192,dynamic_img_size=True)
    m.load_state_dict(b.load_file(str(b.WEIGHT)),strict=True);m.eval().to(D)
    for p in m.parameters():p.requires_grad_(False)
    return m
@torch.inference_mode()
def tokens(model,traces,view):
    chunks=[]
    for st in range(0,len(traces),24):
        im=b.a.screen.make_images(traces[st:st+24],view,192,D)
        with torch.autocast('cuda',dtype=torch.float16):z=b.raw_readout(model.forward_intermediates(im,indices=[8,9,10,11],norm=False,output_fmt='NLC',intermediates_only=True))
        chunks.append(z.half().float())
    return torch.cat(chunks)
@torch.inference_mode()
def prepare(model,traces,labels,seed):
    states={}
    for vi,v in enumerate(b.VIEWS):
        z=tokens(model,traces,v);states[v]=[]
        for c in range(6):
            torch.manual_seed(61000+vi*10000+seed*100+40+c)
            mu,u,_=b.a.screen.fit_pca(z[labels==c].reshape(-1,384),.99,64);states[v].append((mu,u))
    return states
@torch.inference_mode()
def predict(model,states,traces):
    sc=[]
    for v in b.VIEWS:
        z=tokens(model,traces,v).reshape(-1,384);values=[]
        for mu,u in states[v]:
            a=z-mu;values.append((a.square().sum(1)-(a@u).square().sum(1)).clamp_min(0).sqrt().reshape(-1,144).mean(1))
        sc.append(torch.stack(values,1))
    return ((2*sc[0]+sc[1])/3).argmin(1).cpu().numpy()
@torch.inference_mode()
def predict_cnn(model,traces):
    x=torch.as_tensor(np.asarray(traces,np.float32),device=D);x=old.original.sup.normalize(x)
    return model(x.unsqueeze(1)).argmax(1).cpu().numpy()
def main():
    if (O/'complete.json').exists():return
    assert not (O/'preparation_raw.csv').exists(),'Preserve incomplete runs; choose a fresh output subfolder before rerunning.'
    idsq=b.PARTS['validation'][:120];qx=np.array(b.a.TRACES[idsq],dtype=np.float32)
    dump('protocol.json',dict(methods=['1D-CNN','Native DINOv3','LUC-DINO'],K=16,seeds=list(range(20)),support_ids={str(i):b.ids(i,16).tolist() for i in range(20)},queries=idsq.tolist(),device=str(D),gpu=torch.cuda.get_device_name(D),torch=torch.__version__,timm=b.timm.__version__,cpu_threads=6,preparation_repeats=1,query_warmups=5,query_repeats=20,batches=[1,24],timing_scope='Raw CPU arrays through support fitting / prediction returned to CPU; pretrained model loading and data disk I/O excluded; warmed library context; CNN construction and training included',cnn_updates=900,cnn_lr=.001,private_data_uploaded=False))
    prep=[];inf=[];mem=[];sizes=[];checks=[];loadtimes=[];started=time.time()
    for seed in range(20):
        ids=b.ids(seed,16);sx=np.array(b.a.TRACES[ids],np.float32);sy=b.a.Y[ids]
        methods=['1D-CNN','Native DINOv3','LUC-DINO'];methods=methods[seed%3:]+methods[:seed%3]
        for method in methods:
            hooks=[];states=None
            if method=='1D-CNN':
                def fit():return old.original.train(old.original.BUILDERS['FewShot-1D-CNN'],sx,sy,np.arange(96),seed,16,.001,900,D)[0]
                if seed==0:
                    warm=fit();del warm;clean()
                model,rec=timed(fit,True);model.eval();model.zero_grad(set_to_none=True)
                checkpoint=torch.load(old.checkpoint(seed),weights_only=True,map_location='cpu')
                err=max(float((v.cpu().float()-checkpoint[k].float()).abs().max()) for k,v in model.state_dict().items());assert err<1e-6,err
                checks.append(dict(seed=seed,method=method,checkpoint_error=err));del checkpoint
                run=lambda x:predict_cnn(model,x)
            else:
                model,loadrec=timed(backbone);loadtimes.append(dict(seed=seed,method=method,**loadrec))
                before=b.a.old.tensor_digest(model)
                if method=='LUC-DINO':
                    def correct(mod,args,out):
                        delta=out[:,5:]-args[0][:,5:];u=F.normalize(delta.mean(1),dim=-1)
                        y=out.clone();y[:,5:]-=.25*(delta*u[:,None]).sum(-1,keepdim=True)*u[:,None];return y
                    for i in range(8,12):hooks.append(model.blocks[i].register_forward_hook(correct))
                warm=prepare(model,sx,sy,seed);del warm;clean()
                states,rec=timed(lambda:prepare(model,sx,sy,seed),True)
                run=lambda x:predict(model,states,x)
                predictions=np.concatenate([run(qx[i:i+24]) for i in range(0,120,24)])
                ref=np.load(s.R/'predictions'/f'{s.PRIMARY if method=="LUC-DINO" else "native"}_validation.npz')['predictions'][seed,2,:120]
                mismatches=int((predictions!=ref).sum());assert mismatches==0,(seed,method,mismatches)
                after=b.a.old.tensor_digest(model);assert before==after and all(p.grad is None for p in model.parameters())
                checks.append(dict(seed=seed,method=method,prediction_mismatches=mismatches,unchanged_weights=before==after))
            prep.append(dict(seed=seed,method=method,**rec))
            sizes.append(dict(seed=seed,method=method,parameters=sum(p.numel() for p in model.parameters()),network_bytes=old.tensor_bytes(model.state_dict()),state_bytes=old.tensor_bytes(states)))
            for batch in [1,24]:
                for j in range(5):z=run(qx[:batch]);del z
                z,memory=timed(lambda:run(qx[:batch]),True);del z
                mem.append(dict(seed=seed,method=method,batch=batch,**memory))
                for repeat in range(20):
                    st=repeat*batch%(120-batch+1);z,v=timed(lambda:run(qx[st:st+batch]));del z
                    inf.append(dict(seed=seed,method=method,batch=batch,repeat=repeat,seconds=v['seconds']))
            for h in hooks:h.remove()
            del model,states,run;clean()
            for n,rows in [('preparation_raw.csv',prep),('inference_raw.csv',inf),('memory_raw.csv',mem),('storage_raw.csv',sizes),('model_loading_raw.csv',loadtimes)]:pd.DataFrame(rows).to_csv(O/n,index=False)
            dump('checks.json',checks)
            print(json.dumps(dict(seed=seed,method=method,seconds=round(time.time()-started,1))),flush=True)
    dump('complete.json',dict(preparation_runs=len(prep),inference_runs=len(inf),memory_runs=len(mem),seconds=time.time()-started,own_neural_updates=0,cnn_training_updates=900,checks=len(checks)))
if __name__=='__main__':main()
