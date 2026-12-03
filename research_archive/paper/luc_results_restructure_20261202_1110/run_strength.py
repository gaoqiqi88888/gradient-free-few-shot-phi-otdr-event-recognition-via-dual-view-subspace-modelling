from pathlib import Path
import os, sys, importlib.util, json, time, gc
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
sys.dont_write_bytecode=True
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score, accuracy_score
R=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('study',R.parent/'dinov3_update_mechanism_20261201/run_study.py')
s=importlib.util.module_from_spec(spec);spec.loader.exec_module(s)
b=s.b;D=b.D;T=R/'strength';V=b.VIEWS
for n in ['features','scores','checks']:(T/n).mkdir(parents=True,exist_ok=True)
torch.cuda.set_device(D);torch.set_num_threads(6);b.threadpool_limits(6)
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.benchmark=False
def dump(name,x):(T/name).write_text(json.dumps(x,indent=2),encoding='utf-8')
def note(**x):print(json.dumps(x),flush=True);dump('progress.json',x)

@torch.inference_mode()
def main():
    if (T/'complete.json').exists():return
    dump('protocol.json',dict(strengths=[0,.125,.25,.5,1.],seeds=list(range(20)),K=16,partition='validation',blocks=[9,10,11,12],fusion='2:1',selection='none; gamma=.25 remains fixed',query_ids=b.PARTS['validation'].tolist(),support_ids={str(i):b.ids(i,16).tolist() for i in range(20)},neural_updates=0))
    model=b.timm.create_model('vit_small_patch16_dinov3',pretrained=False,num_classes=0,img_size=192,dynamic_img_size=True)
    model.load_state_dict(b.load_file(str(b.WEIGHT)),strict=True);model.eval().to(D)
    for p in model.parameters():p.requires_grad_(False)
    before=b.a.old.tensor_digest(model);state={'gamma':0.};hooks=[]
    def modify(mod,args,out):
        delta=out[:,5:]-args[0][:,5:];u=F.normalize(delta.mean(1),dim=-1)
        value=out.clone();value[:,5:]-=state['gamma']*(delta*u[:,None]).sum(-1,keepdim=True)*u[:,None]
        return value
    for i in range(8,12):hooks.append(model.blocks[i].register_forward_hook(modify))
    checks=[]
    for part in ['support','validation']:
        ids=b.PARTS[part]
        for view in V:
            for gamma in [.125,.5,1.]:
                dest=T/'features'/f'g{gamma}_{part}_{view}.npy'
                receipt=T/'checks'/f'g{gamma}_{part}_{view}.json'
                if receipt.exists():continue
                arr=np.lib.format.open_memmap(dest,mode='w+',dtype=np.float16,shape=(len(ids),144,384))
                for st in range(0,len(ids),24):
                    images=b.a.screen.make_images(b.a.TRACES[ids[st:st+24]],view,192,D)
                    with torch.autocast('cuda',dtype=torch.float16):
                        if st==0:
                            for g,old in [(0.,s.r.BASE/'features'/f'dinov3_{part}_{view}.npy'),(.25,s.fpath(s.PRIMARY,part,view))]:
                                state['gamma']=g
                                z=b.raw_readout(model.forward_intermediates(images,indices=[8,9,10,11],norm=False,output_fmt='NLC',intermediates_only=True))
                                err=float(np.abs(z.cpu().half().numpy().astype(np.float32)-np.asarray(np.load(old,mmap_mode='r')[:len(images)],np.float32)).max())
                                assert err<1e-5,(g,err)
                                checks.append(dict(part=part,view=view,gamma=g,max_cache_error=err))
                        state['gamma']=gamma
                        z=b.raw_readout(model.forward_intermediates(images,indices=[8,9,10,11],norm=False,output_fmt='NLC',intermediates_only=True))
                    assert torch.isfinite(z).all();arr[st:st+len(images)]=z.cpu().half().numpy()
                    if st%2400==0:note(stage='extract',part=part,view=view,gamma=gamma,records=st,total=len(ids))
                arr.flush();del arr;dump(str(receipt.relative_to(T)),dict(complete=True,records=len(ids)))
    after=b.a.old.tensor_digest(model);assert before==after and all(p.grad is None and not p.requires_grad for p in model.parameters())
    for h in hooks:h.remove()
    del model;gc.collect();torch.cuda.empty_cache()
    rows=[];truth=b.a.Y[b.PARTS['validation']]
    for gamma in [0.,.125,.25,.5,1.]:
        vs=[]
        for vi,view in enumerate(V):
            if gamma in [0.,.25]:
                vs.append(s.load_scores('native' if gamma==0 else s.PRIMARY,'validation',view)[:,2]);continue
            dest=T/'scores'/f'g{gamma}_{view}.npz'
            if dest.exists():vs.append(np.load(dest)['scores']);continue
            support=np.load(T/'features'/f'g{gamma}_support_{view}.npy',mmap_mode='r')
            q=torch.tensor(np.array(np.load(T/'features'/f'g{gamma}_validation_{view}.npy',mmap_mode='r'),dtype=np.float32),device=D)
            scores=np.empty((20,len(q),6),np.float32)
            for seed in range(20):
                ids=b.ids(seed,16);sx=torch.tensor(np.array(support[[b.LOOKUP[int(i)] for i in ids]],dtype=np.float32),device=D)
                for c in range(6):
                    torch.manual_seed(61000+vi*10000+seed*100+40+c)
                    mu,u,_=b.a.screen.fit_pca(sx[b.a.Y[ids]==c].reshape(-1,384),.99,64)
                    for st in range(0,len(q),96):
                        z=q[st:st+96].reshape(-1,384)-mu
                        scores[seed,st:st+96,c]=(z.square().sum(1)-(z@u).square().sum(1)).clamp_min(0).sqrt().reshape(-1,144).mean(1).cpu().numpy()
                if seed%5==4:note(stage='score',gamma=gamma,view=view,seed=seed)
            np.savez_compressed(dest,scores=scores,query_indices=b.PARTS['validation'],query_labels=truth,seeds=np.arange(20),K=16);vs.append(scores)
            del q,sx;gc.collect();torch.cuda.empty_cache()
        pred=((2*vs[0]+vs[1])/3).argmin(-1)
        np.savez_compressed(T/f'predictions_g{gamma}.npz',predictions=pred,truth=truth,query_indices=b.PARTS['validation'])
        for seed in range(20):rows.append(dict(gamma=gamma,seed=seed,K=16,split='validation',f1=100*f1_score(truth,pred[seed],average='macro'),accuracy=100*accuracy_score(truth,pred[seed])))
    df=pd.DataFrame(rows);df.to_csv(T/'raw.csv',index=False);df.groupby('gamma')[['f1','accuracy']].agg(['mean','std']).to_csv(T/'summary.csv')
    dump('complete.json',dict(checks=checks,weights_before=before,weights_after=after,neural_updates=0,evaluations=100,new_evaluations=60,reused_evaluations=40))
    print(df.groupby('gamma').f1.agg(['mean','std']).to_string(),flush=True)
if __name__=='__main__':main()
