"""Re-run a locked baseline, or the original bounded validation search.

Baseline training is optional and separate from gradient-free LUC inference.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
import torch
from luc_dino.data import load_data,support_ids
from luc_dino.baselines import BUILDERS,train,predict
from luc_dino.cli import fresh,metrics,save_json

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',required=True);p.add_argument('--output',required=True)
    p.add_argument('--method',choices=list(BUILDERS),required=True)
    p.add_argument('--shots',type=int,nargs='+',default=[1,4,16],choices=[1,4,16])
    p.add_argument('--seeds',type=int,nargs='+',default=list(range(20)),choices=range(20))
    p.add_argument('--search',action='store_true',help='Repeat validation search; otherwise use the paper locks.')
    p.add_argument('--device',default='cuda:0' if torch.cuda.is_available() else 'cpu')
    args=p.parse_args();out=fresh(args.output);x,y,sp,_=load_data(args.config)
    locks=json.loads((Path(__file__).resolve().parents[1]/'configs/neural_locks.json').read_text())
    torch.set_num_threads(6);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    rows=[]
    for k in args.shots:
        lock=locks[args.method][str(k)]
        candidates=[(u,lr) for u in [300,900] for lr in [.001,.0003]] if args.search else [(lock['updates'],lock['lr'])]
        val=[]
        for updates,lr in candidates:
            for seed in args.seeds:
                si=support_ids(y,sp['train'],seed,k)
                model=train(BUILDERS[args.method],x,y,si,seed,k,lr,updates,args.device)
                prediction=predict(model,x,sp['validation'],args.device)
                tag=f'K{k}_s{seed}_u{updates}_lr{lr}'
                torch.save(model.cpu().state_dict(),out/f'{tag}.pt')
                val.append({'K':k,'seed':seed,'updates':updates,'lr':lr,**metrics(y[sp['validation']],prediction)})
        ranking=pd.DataFrame(val).groupby(['updates','lr']).macro_f1.mean().reset_index().sort_values(['macro_f1','updates','lr'],ascending=[False,True,True])
        selected=ranking.iloc[0];updates=int(selected.updates);lr=float(selected.lr)
        save_json(out/f'lock_K{k}.json',{'updates':updates,'lr':lr,'validation_candidates':val,'test_read':False})
        for seed in args.seeds:
            model=BUILDERS[args.method]().to(args.device)
            model.load_state_dict(torch.load(out/f'K{k}_s{seed}_u{updates}_lr{lr}.pt',map_location=args.device,weights_only=True))
            pred=predict(model,x,sp['test'],args.device)
            np.savez_compressed(out/f'test_K{k}_s{seed}.npz',prediction=pred)
            rows.append({'method':args.method,'K':k,'seed':seed,**metrics(y[sp['test']],pred)})
    pd.DataFrame(rows).to_csv(out/'test_raw.csv',index=False)
if __name__=='__main__':main()
