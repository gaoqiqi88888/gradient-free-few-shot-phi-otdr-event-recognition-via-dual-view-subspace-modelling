"""Extract, evaluate, fit and predict using private local data."""
from pathlib import Path
import argparse,json,platform
import importlib.metadata
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score,balanced_accuracy_score,f1_score
from .data import load_data,support_ids
from .views import VIEWS,make_images
from .encoder import load_backbone,encode_images,sha256,WEIGHTS_SHA256
from .model import SHOTS,fit_state,score_features,predict_batch,simple_shot

def save_json(path,obj):Path(path).write_text(json.dumps(obj,indent=2),encoding='utf-8')
def fresh(path):
    p=Path(path);p.mkdir(parents=True,exist_ok=False);return p
def to_device(obj,device):
    if torch.is_tensor(obj):return obj.to(device)
    if isinstance(obj,dict):return {k:to_device(v,device) for k,v in obj.items()}
    if isinstance(obj,list):return [to_device(v,device) for v in obj]
    return obj
def environment():
    return {'python':platform.python_version(),'packages':{p:importlib.metadata.version(p) for p in ['torch','timm','numpy','scikit-learn']},'cuda':torch.version.cuda}
def metrics(y,p):
    return dict(accuracy=100*accuracy_score(y,p),macro_f1=100*f1_score(y,p,average='macro'),balanced_accuracy=100*balanced_accuracy_score(y,p))

def extract(args):
    x,y,splits,paths=load_data(args.config)
    ids=np.unique(np.concatenate([splits['validation'],splits['test'],*[support_ids(y,splits['train'],s,16) for s in range(20)]]))
    model=load_backbone(args.weights,args.device,args.gamma,tuple(args.blocks));out=fresh(args.output)
    np.save(out/'indices.npy',ids)
    for v in VIEWS:
        f=np.lib.format.open_memmap(out/f'{v}.npy',mode='w+',dtype=np.float16,shape=(len(ids),144,384))
        for start in range(0,len(ids),24):
            f[start:start+24]=encode_images(model,make_images(np.array(x[ids[start:start+24]]),v,args.device)).cpu().half().numpy()
        f.flush();del f
    files=['indices.npy',*[f'{v}.npy' for v in VIEWS]]
    save_json(out/'manifest.json',{'encoder':model.luc_config,'data_sha256':{k:sha256(v) for k,v in paths.items()},'files_sha256':{n:sha256(out/n) for n in files},'environment':environment()})

def load_cache(path,paths):
    path=Path(path);m=json.loads((path/'manifest.json').read_text(encoding='utf-8'))
    if m['encoder']['weights_sha256']!=WEIGHTS_SHA256:raise ValueError('Wrong backbone cache.')
    if any(sha256(p)!=m['data_sha256'][k] for k,p in paths.items()):raise ValueError('Cache/data identity mismatch.')
    for n,h in m['files_sha256'].items():
        if Path(n).name!=n or sha256(path/n)!=h:raise ValueError('Invalid or modified cache file.')
    ids=np.load(path/'indices.npy',allow_pickle=False)
    if ids.ndim!=1 or len(np.unique(ids))!=len(ids) or not np.issubdtype(ids.dtype,np.integer):raise ValueError('Invalid cache indices.')
    features={v:np.load(path/f'{v}.npy',mmap_mode='r',allow_pickle=False) for v in VIEWS}
    if any(f.shape!=(len(ids),144,384) or f.dtype!=np.float16 for f in features.values()):raise ValueError('Unexpected cache array.')
    return features,{int(i):j for j,i in enumerate(ids)},m
def take(features,lookup,ids,device):
    pos=[lookup[int(i)] for i in ids]
    return {v:torch.from_numpy(np.array(f[pos],dtype=np.float32)).to(device) for v,f in features.items()}

def evaluate(args):
    _,y,splits,paths=load_data(args.config);f,lookup,m=load_cache(args.cache,paths);out=fresh(args.output);rows=[]
    if args.rule in ['simpleshot','subspacead'] and m['encoder']['gamma']!=0:raise ValueError('Published visual baselines require native (gamma=0) features.')
    for seed in args.seeds:
        for k in args.shots:
            si=support_ids(y,splits['train'],seed,k);sf=take(f,lookup,si,args.device)
            state=None if args.rule=='simpleshot' else fit_state(sf,y[si],seed,k)
            for split in args.splits:
                qi=splits[split];parts=[];scores=[]
                for start in range(0,len(qi),96):
                    qf=take(f,lookup,qi[start:start+96],args.device)
                    if args.rule=='simpleshot':p,s=simple_shot(sf,y[si],qf,k)
                    else:
                        result=score_features(qf,state,args.rule);p,s=result['prediction'],result['class_scores']
                    parts.append(p.cpu().numpy());scores.append(s.cpu().numpy())
                p=np.concatenate(parts)
                rows.append({'split':split,'seed':seed,'K':k,'rule':args.rule,**metrics(y[qi],p)})
                np.savez_compressed(out/f'{split}_seed{seed}_K{k}.npz',prediction=p,class_scores=np.concatenate(scores),query_indices=qi,support_indices=si)
    df=pd.DataFrame(rows);df.to_csv(out/'raw.csv',index=False)
    df.groupby(['split','K'])[['accuracy','macro_f1','balanced_accuracy']].agg(['mean','std','count']).to_csv(out/'summary.csv')
    save_json(out/'receipt.json',{'encoder':m['encoder'],'rule':args.rule,'environment':environment(),'neural_gradient_updates':0,'evaluations':len(rows),'uncertainty':'sample SD across support draws on fixed queries'})

def fit(args):
    _,y,splits,paths=load_data(args.config);f,lookup,m=load_cache(args.cache,paths)
    if Path(args.output).exists():raise FileExistsError(args.output)
    si=support_ids(y,splits['train'],args.seed,args.shot)
    state=fit_state(take(f,lookup,si,args.device),y[si],args.seed,args.shot)
    state['encoder']=m['encoder'];Path(args.output).parent.mkdir(parents=True,exist_ok=True)
    torch.save(to_device(state,'cpu'),args.output)

def predict(args):
    if Path(args.output).exists():raise FileExistsError(args.output)
    state=torch.load(args.state,map_location=args.device,weights_only=True)
    if state.get('format_version')!=1 or state['encoder']['weights_sha256']!=WEIGHTS_SHA256:raise ValueError('Wrong state format or backbone.')
    cfg=state['encoder'];model=load_backbone(args.weights,args.device,cfg['gamma'],tuple(cfg['blocks']))
    x=np.load(args.traces,mmap_mode='r',allow_pickle=False)
    if x.ndim!=2 or x.shape[1]!=4096 or not len(x):raise ValueError('Expected nonempty (N,4096) traces.')
    pieces=[];scores=[]
    for start in range(0,len(x),24):
        result=predict_batch(np.array(x[start:start+24],dtype=np.float32),model,state,args.device)
        pieces.append(result['prediction'].cpu().numpy());scores.append(result['class_scores'].cpu().numpy())
    Path(args.output).parent.mkdir(parents=True,exist_ok=True)
    with Path(args.output).open('xb') as stream:np.savez_compressed(stream,prediction=np.concatenate(pieces),class_scores=np.concatenate(scores))

def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    for name in ['extract','evaluate','fit','predict']:
        p=sub.add_parser(name);p.add_argument('--output',required=True);p.add_argument('--device',default='cuda:0' if torch.cuda.is_available() else 'cpu')
        if name!='predict':p.add_argument('--config',default='configs/data.example.json')
        if name in ['extract','predict']:p.add_argument('--weights',required=True)
        if name in ['evaluate','fit']:p.add_argument('--cache',required=True)
        if name=='extract':p.add_argument('--gamma',type=float,default=.25);p.add_argument('--blocks',type=int,nargs='+',default=[9,10,11,12])
        if name=='evaluate':
            p.add_argument('--seeds',type=int,nargs='+',choices=range(20),default=list(range(20)))
            p.add_argument('--shots',type=int,nargs='+',choices=SHOTS,default=[1,4,16])
            p.add_argument('--splits',nargs='+',choices=['validation','test'],default=['validation','test'])
            p.add_argument('--rule',choices=['proposed','equal','log_stft','reshape64','simpleshot','subspacead'],default='proposed')
        if name=='fit':p.add_argument('--seed',type=int,choices=range(20),default=0);p.add_argument('--shot',type=int,choices=SHOTS,default=16)
        if name=='predict':p.add_argument('--state',required=True);p.add_argument('--traces',required=True)
        p.set_defaults(function=globals()[name])
    args=parser.parse_args()
    if args.command=='evaluate':
        for key in ['seeds','shots','splits']:
            if len(getattr(args,key))!=len(set(getattr(args,key))):parser.error(f'Duplicate {key}.')
    torch.set_num_threads(6);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.benchmark=False
    args.function(args)
if __name__=='__main__':main()
