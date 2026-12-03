"""Locked LUC readout extension and auditable patch-residual explanations."""
from pathlib import Path
import os, ast, json, time, hashlib
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import numpy as np
import torch
import torch.nn.functional as F
from threadpoolctl import threadpool_limits

R=Path(__file__).resolve().parent; P=R.parent
OLD=P/'dinov3_frozen_routes_20261201'
HISTPATH=P/'tr20_reconstruction_20261201/protocol.json'
H=json.loads(HISTPATH.read_text(encoding='utf-8'))
KS=[1,2,4,8,16]; VIEWS=['log_stft','reshape64']; D=torch.device('cuda:1')
Y=np.load(H['data']['labels']); SPLITS=np.load(H['data']['split'])
SUPPORT=np.unique(np.concatenate([H['support_ids'][f'{s}_16'] for s in range(20)]))
LOOKUP={int(v):i for i,v in enumerate(SUPPORT)}
EXAMPLES=np.array([w['record_id'] for w in json.loads((P/'luc_six_local_20261202/windows.json').read_text())])
START=time.time(); CHECKS=[]
for folder in ['models','scores','checks','reports','figures']:(R/folder).mkdir(exist_ok=True)
src=P/'otdr_fewshot_screen_20261115/run_screen.py'
tree=ast.parse(src.read_text(encoding='utf-8'))
ns={'torch':torch,'np':np,'F':F}
defs=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ['fit_pca','normalize_traces','standardize_images','make_images']]
exec(compile(ast.Module(body=defs,type_ignores=[]),str(src),'exec'),ns)

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for buf in iter(lambda:f.read(8*1024*1024),b''):h.update(buf)
    return h.hexdigest()
def dump(n,v):(R/n).write_text(json.dumps(v,indent=2,ensure_ascii=False),encoding='utf-8')
def progress(stage,**kw):
    v=dict(stage=stage,seconds=round(time.time()-START,1),**kw);dump('progress.json',v);print(json.dumps(v),flush=True)
def ids(s,k):return np.array(H['support_ids'][f'{s}_{k}'])
def state_path(view,s,k,c):
    folder=OLD if k in [1,4,16] else R
    return folder/'models'/f'update25_l4_{view}_{s}_{k}_{c}.pt'

@torch.inference_mode()
def main():
    torch.set_num_threads(6);threadpool_limits(6);torch.cuda.set_device(D)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.benchmark=False
    for s in range(20):
        for k in KS:
            si=ids(s,k)
            assert len(np.unique(si))==6*k and np.isin(si,SPLITS['train']).all()
            assert np.array_equal(Y[si],np.repeat(np.arange(6),k))
            assert np.array_equal(si.reshape(6,k),ids(s,16).reshape(6,16)[:,:k])
    protocol=dict(encoder='LUC-DINO; common_09_12/update25_l4',shots=KS,seeds=list(range(20)),
        source_protocol=str(HISTPATH),source_protocol_sha256=sha(HISTPATH),
        figure_records=EXAMPLES.tolist(),figure_seed=0,protocol_md_sha256=sha(R/'protocol.md'),
        query_tokens_shared_across_K=True,neural_updates=0,original_scores_reused=[1,4,16],new_PCA_budgets=[2,8])
    dump('protocol.json',protocol)
    for vi,view in enumerate(VIEWS):
        sf=OLD/'features'/f'update25_l4_support_{view}.npy'
        support=np.load(sf,mmap_mode='r');assert support.shape==(len(SUPPORT),144,384)
        states={}; ranks=[]
        for s in range(20):
            for ki,k in enumerate(KS):
                si=ids(s,k)
                for c in range(6):
                    sp=state_path(view,s,k,c)
                    if sp.exists():mu,u=torch.load(sp,weights_only=True,map_location=D)
                    else:
                        assert k in [2,8]
                        ix=si[Y[si]==c]
                        sx=torch.tensor(np.array(support[[LOOKUP[int(i)] for i in ix]],np.float32),device=D).reshape(-1,384)
                        torch.manual_seed(61000+vi*10000+s*100+ki*10+c)
                        mu,u,_=ns['fit_pca'](sx,.99,64)
                        torch.save([mu.cpu(),u.cpu()],sp)
                    assert float((u.T@u-torch.eye(u.shape[1],device=D)).abs().max())<1e-4
                    states[s,k,c]=(mu,u)
                    ranks.append(dict(seed=s,K=k,cls=c,rank=u.shape[1]))
        dump(f'checks/ranks_{view}.json',ranks)
        progress('PCA_ready',view=view)
        for part in ['validation','test']:
            dest=R/'scores'/f'{part}_{view}.npz'
            if dest.exists():continue
            qi=SPLITS[part]; y=Y[qi]
            qf=OLD/'features'/f'update25_l4_{part}_{view}.npy'
            q=torch.tensor(np.array(np.load(qf,mmap_mode='r'),np.float32),device=D)
            assert q.shape==(5013,144,384)
            old=np.load(OLD/'scores'/f'update25_l4_{part}_{view}_20.npz')
            assert np.array_equal(old['query_indices'],qi) and np.array_equal(old['query_labels'],y)
            out=np.empty((20,5,len(qi),6),np.float32)
            epos=np.array([int(np.flatnonzero(qi==i)[0]) for i in EXAMPLES]) if part=='validation' else None
            maps=np.empty((5,6,6,144),np.float32) if part=='validation' else None
            for s in range(20):
                for ki,k in enumerate(KS):
                    if k in [1,4,16]:out[s,ki]=old['scores'][s,list(old['shots']).index(k)]
                    for c in range(6):
                        mu,u=states[s,k,c]
                        if k in [2,8]:
                            for st in range(0,len(q),96):
                                z=q[st:st+96].reshape(-1,384)-mu
                                res=(z.square().sum(1)-(z@u).square().sum(1)).clamp_min(0).sqrt()
                                out[s,ki,st:st+96,c]=res.reshape(-1,144).mean(1).cpu().numpy()
                        if s==0:
                            # Audit cached and new scores and independent explicit residuals.
                            pos=epos if epos is not None else np.arange(6)
                            z=q[pos].reshape(-1,384)-mu
                            rr=(z.square().sum(1)-(z@u).square().sum(1)).clamp_min(0).sqrt()
                            explicit=(z-(z@u)@u.T).norm(dim=1)
                            re=float((rr-explicit).abs().max());assert re<2e-4,re
                            e=float(np.abs(rr.reshape(-1,144).mean(1).cpu().numpy()-out[s,ki,pos,c]).max());assert e<2e-6,e
                            CHECKS.append(dict(view=view,split=part,K=k,cls=c,score_error=e,explicit_residual_error=re))
                            if maps is not None:maps[ki,:,c]=rr.reshape(6,144).cpu().numpy()
                if s%5==4:progress('scoring',view=view,split=part,draws_done=s+1)
            assert np.isfinite(out).all()
            np.savez_compressed(dest,scores=out,query_indices=qi,query_labels=y,shots=KS,seeds=np.arange(20))
            if maps is not None:
                raw=np.load(H['data']['traces'],mmap_mode='r')[EXAMPLES].copy()
                inputs=ns['make_images'](raw,view,192,D)
                gray=(inputs[:,0]*.229+.485).cpu().numpy()
                np.savez_compressed(R/f'maps_{view}.npz',residuals=maps,record_ids=EXAMPLES,query_labels=Y[EXAMPLES],query_positions=epos,
                    shots=KS,seed=0,inputs=gray,raw=raw,query_tokens=q[epos].cpu().half().numpy())
            del q;torch.cuda.empty_cache()
        del states
    if CHECKS:dump('checks/score_and_projection.json',CHECKS)
    sources=[HISTPATH,src,R/'protocol.md']
    sources += [OLD/'features'/f'update25_l4_{part}_{view}.npy' for view in VIEWS for part in ['support','validation','test']]
    sources += [OLD/'scores'/f'update25_l4_{part}_{view}_20.npz' for view in VIEWS for part in ['validation','test']]
    dump('provenance.json',[dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p)) for p in sources])
    dump('computation_complete.json',dict(evaluations=200,new_evaluations=80,reused_evaluations=120,neural_updates=0,seconds=time.time()-START))
    progress('complete')
if __name__=='__main__':main()
