"""Prospectively specified completion of the existing six-class experiments.

The historical test split is not globally untouched. New model selection uses
validation only; test predictions are produced after each model/K is locked.
"""
from pathlib import Path
import argparse, hashlib, json, math, random, sys, time
import numpy as np
import pandas as pd
import torch

OUT = Path(__file__).resolve().parent
OLD = OUT.parent / 'photonics_crossview_scope_20261116'
FORMAL = OUT.parent / 'otdr_fewshot_formal_20261115'
sys.path[:0] = [str(OLD), str(FORMAL)]
import formal_common as common
import run_k16_supervised_baselines as sup
import run_k32_quick_screen as scope
from run_fewshot_1dcnn import Small1DCNN

SEEDS = list(range(5))
SHOTS = [16, 32, 64]
BUILDERS = {'FewShot-1D-CNN': lambda num_classes: Small1DCNN(num_classes), **sup.MODEL_BUILDERS}

def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding='utf-8')

def inputs():
    x = np.load(common.DATA_DIR / 'traces.npy', mmap_mode='r')
    y = np.load(common.DATA_DIR / 'labels.npy')
    split = np.load(common.SPLIT_PATH)
    ref = common.load_protocol()['formal']['support_orders']
    orders = {}
    for seed in SEEDS:
        rng = np.random.default_rng(41000 + seed)
        orders[seed] = {}
        for c in range(6):
            ids = split['train'][y[split['train']] == c].copy()
            rng.shuffle(ids)
            orders[seed][c] = ids[:64].tolist()
            assert orders[seed][c][:16] == ref[str(seed)][str(c)][:16]
    assert not (set(split['train']) & set(split['test']))
    assert not (set(split['validation']) & set(split['test']))
    return x, y, split, orders

def summarise(raw):
    return raw.groupby(['method','split','shot']).agg(
        n=('seed','count'), accuracy_mean=('accuracy','mean'), accuracy_sd=('accuracy','std'),
        balanced_accuracy_mean=('balanced_accuracy','mean'), balanced_accuracy_sd=('balanced_accuracy','std'),
        macro_f1_mean=('macro_f1','mean'), macro_f1_sd=('macro_f1','std')).reset_index()

def protocol():
    _, y, sp, orders = inputs()
    p = {
        'status': 'specified_before_completion_runs', 'shots': SHOTS, 'seeds': SEEDS,
        'data': str(common.DATA_DIR), 'split': str(common.SPLIT_PATH),
        'split_sha256': common.sha256(common.SPLIT_PATH),
        'split_counts': {k: len(sp[k]) for k in sp.files}, 'support_orders': orders,
        'selection': 'per model and K, highest mean full-validation macro-F1 across five support seeds; ties prefer fewer updates then lower learning rate',
        'supervised_grid': {'updates': [300,900], 'learning_rate': [0.001,0.0003]},
        'supervised': {'optimizer':'AdamW','weight_decay':0.0001,'batch_size':64,'clip':1,
            'normalization':'per-trace zero mean/unit RMS','augmentation':'amplitude U(0.9,1.1), Gaussian SD 0.02',
            'schedule':'cosine over each candidate budget','checkpoint':'final update'},
        'scope': {'encoder':'frozen DINOv2-S/14','views':scope.VIEWS,'image_size':168,
            'layers':[8,9,10,11],'PCA_variance':0.99,'rank_cap':64,'fusion':'arithmetic mean',
            'query_scoring':'existing formal_common.class_scores; FP16 nearest-memory products',
            'PCA_seed':'61000 + view*10000 + support_seed*100 + shot_position*10 + class; positions 4/5/6'},
        'limits':['Historical test split informed prior development.',
            'Five support seeds measure support selection, not independent acquisitions.',
            'Validation labels are additional development supervision.',
            'YOLO-A30 and CLWTNet are local inspired implementations.',
            'A bounded grid is not an exhaustive optimum.']}
    save_json(OUT/'experiments'/'protocol.json',p)

def scope_run():
    started=time.time()
    dest=OUT/'experiments'/'scope'; dest.mkdir(parents=True,exist_ok=True)
    x,y,sp,orders=inputs()
    device=torch.device('cuda:0')
    support_ids=np.asarray(sorted({i for byclass in orders.values() for ids in byclass.values() for i in ids}))
    query_ids=np.concatenate([sp['validation'],sp['test']])
    required=np.concatenate([support_ids,query_ids])
    assert len(np.unique(required))==len(required)
    scope.OUTPUT_DIR=dest
    model=None
    for v,view in enumerate(scope.VIEWS):
        done=all((dest/f'{view}_k{k}_s{s}.npz').exists() for k in SHOTS for s in SEEDS)
        if done: continue
        if model is None: model=scope.screen.load_backbone(device)
        features=scope.load_features(x,required,view,model,device)
        lookup={int(i):n for n,i in enumerate(required)}
        query=torch.from_numpy(np.asarray(features[len(support_ids):],dtype=np.float32)).to(device)
        with torch.inference_mode():
            for seed in SEEDS:
                for shot in SHOTS:
                    path=dest/f'{view}_k{shot}_s{seed}.npz'
                    if path.exists(): continue
                    matrices={key:np.empty((len(query_ids),6),np.float32) for key in ('scope_mean','memory_mean','pca_tvar01')}
                    for c in range(6):
                        ss=torch.from_numpy(np.asarray(features[[lookup[i] for i in orders[seed][c][:shot]]],dtype=np.float32)).to(device).reshape(-1,features.shape[-1])
                        torch.manual_seed(61000+v*10000+seed*100+(4+SHOTS.index(shot))*10+c)
                        pca=scope.screen.fit_pca(ss,.99,64)
                        scores=common.class_scores(query,ss,pca)
                        for key in matrices: matrices[key][:,c]=scores[key]
                    np.savez_compressed(path,query_indices=query_ids,truth=y[query_ids],**matrices)
                    print(f'SCOPE {view} K={shot} seed={seed}',flush=True)
        del features,query
        torch.cuda.empty_cache()
    rows=[]
    for seed in SEEDS:
        for shot in SHOTS:
            payload={v:np.load(dest/f'{v}_k{shot}_s{seed}.npz') for v in scope.VIEWS}
            matrices={'CrossView-SCOPE':sum(p['scope_mean'] for p in payload.values())/3,
                      'SubspaceAD-style':payload['reshape64']['pca_tvar01'],
                      'Memory-kNN':payload['reshape64']['memory_mean']}
            for method,matrix in matrices.items():
                for split in ('validation','test'):
                    mask=np.isin(query_ids,sp[split]); pred=matrix[mask].argmin(1)
                    rows.append(dict(method=method,split=split,shot=shot,seed=seed,**sup.evaluate(y[query_ids[mask]],pred)))
                    np.savez_compressed(dest/f'pred_{method}_k{shot}_s{seed}_{split}.npz',indices=query_ids[mask],truth=y[query_ids[mask]],prediction=pred)
    raw=pd.DataFrame(rows); raw.to_csv(dest/'raw.csv',index=False); summarise(raw).to_csv(dest/'summary.csv',index=False)
    # K16 verifies that completion reproduces the formal 20-seed pipeline.
    old=pd.read_csv(OLD/'extended_closed_raw.csv')
    check=raw[(raw.shot==16)&(raw.method=='CrossView-SCOPE')].merge(old[(old.shot==16)&(old.method=='CrossView-SCOPE')],on=['method','split','shot','seed'],suffixes=('_new','_old'))
    delta=float((check.macro_f1_new-check.macro_f1_old).abs().max())
    save_json(dest/'receipt.json',{'status':'complete','seconds':time.time()-started,'rows':len(raw),'K16_formal_max_abs_F1_delta':delta})
    assert delta < 1e-10, f'Formal K16 regression: {delta}'

def train(builder,x,y,support,seed,shot,lr,updates,device):
    ts=70000+seed*10+shot
    random.seed(ts); np.random.seed(ts); torch.manual_seed(ts); torch.cuda.manual_seed_all(ts)
    model=builder(num_classes=6).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=1e-4)
    rng=np.random.default_rng(71000+seed*10+shot)
    byclass={c:np.asarray([i for i in support if y[i]==c]) for c in range(6)}
    history=[]
    for t in range(updates):
        ids=np.concatenate([rng.choice(byclass[c],11,replace=True) for c in range(6)])
        ids=ids[rng.permutation(len(ids))[:64]]
        xx=sup.normalize(torch.from_numpy(np.asarray(x[ids],np.float32)).to(device))
        xx=xx*torch.empty((64,1),device=device).uniform_(.9,1.1)+torch.randn_like(xx)*.02
        yy=torch.from_numpy(y[ids].astype(np.int64)).to(device)
        rate=lr*.5*(1+math.cos(math.pi*t/max(1,updates-1)))
        for g in opt.param_groups:g['lr']=rate
        opt.zero_grad(set_to_none=True)
        loss=torch.nn.functional.cross_entropy(model(xx.unsqueeze(1)),yy)
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1); opt.step()
        if t==0 or (t+1)%100==0:history.append({'update':t+1,'loss':float(loss.detach()),'lr':rate})
    return model,history

def supervised_run():
    started=time.time(); dest=OUT/'experiments'/'supervised';dest.mkdir(parents=True,exist_ok=True)
    x,y,sp,orders=inputs(); device=torch.device('cuda:1')
    torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    rows=[]; results=[]; selections=[]
    for method,builder in BUILDERS.items():
        for shot in SHOTS:
            candidates=[]
            for updates in (300,900):
                for lr in (.001,.0003):
                    for seed in SEEDS:
                        key=f'{method}_k{shot}_s{seed}_u{updates}_lr{lr}'
                        report=dest/f'{key}.json'; ckpt=dest/f'{key}.pt'
                        if report.exists(): r=json.loads(report.read_text())
                        else:
                            support=[i for c in range(6) for i in orders[seed][c][:shot]]
                            t0=time.time(); model,history=train(builder,x,y,support,seed,shot,lr,updates,device)
                            torch.cuda.synchronize(device); training_seconds=time.time()-t0
                            pred=sup.predict(model,x,sp['validation'],device)
                            r=dict(method=method,shot=shot,seed=seed,updates=updates,lr=lr,training_seconds=training_seconds,**sup.evaluate(y[sp['validation']],pred))
                            torch.save(model.state_dict(),ckpt)
                            save_json(report,r);save_json(dest/f'{key}_history.json',history)
                            np.savez_compressed(dest/f'{key}_validation.npz',indices=sp['validation'],truth=y[sp['validation']],prediction=pred)
                            del model
                        candidates.append(r);rows.append(r)
                    print(f'VALIDATION {method} K={shot} updates={updates} lr={lr}',flush=True)
            ranking=pd.DataFrame(candidates).groupby(['updates','lr']).macro_f1.mean().reset_index().sort_values(['macro_f1','updates','lr'],ascending=[False,True,True])
            selected=ranking.iloc[0]; u=int(selected['updates']);lr=float(selected['lr'])
            lock=dict(method=method,shot=shot,updates=u,lr=lr,validation_macro_f1=float(selected.macro_f1))
            selections.append(lock);save_json(dest/f'LOCK_{method}_k{shot}.json',lock)
            for seed in SEEDS:
                key=f'{method}_k{shot}_s{seed}_u{u}_lr{lr}'
                path=dest/f'TEST_{key}.npz'
                if path.exists(): pred=np.load(path)['prediction']
                else:
                    model=builder(num_classes=6).to(device);model.load_state_dict(torch.load(dest/f'{key}.pt',map_location=device,weights_only=True))
                    pred=sup.predict(model,x,sp['test'],device)
                    np.savez_compressed(path,indices=sp['test'],truth=y[sp['test']],prediction=pred)
                    del model
                results.append(dict(method=method,shot=shot,seed=seed,split='test',updates=u,lr=lr,**sup.evaluate(y[sp['test']],pred)))
            pd.DataFrame(rows).to_csv(dest/'validation_grid.csv',index=False)
            pd.DataFrame(results).to_csv(dest/'raw.csv',index=False)
            pd.DataFrame(selections).to_csv(dest/'selected_configs.csv',index=False)
            print(f'LOCKED TEST {method} K={shot} updates={u} lr={lr}',flush=True)
    raw=pd.DataFrame(results);summarise(raw).to_csv(dest/'summary.csv',index=False)
    save_json(dest/'receipt.json',{'status':'complete','seconds':time.time()-started,'validation_fits':len(rows),'test_runs':len(results)})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['protocol','scope','supervised']);a=p.parse_args()
    torch.set_num_threads(4)
    if a.mode=='protocol':protocol()
    elif a.mode=='scope':scope_run()
    else:supervised_run()
