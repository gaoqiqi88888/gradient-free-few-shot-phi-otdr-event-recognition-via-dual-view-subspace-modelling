"""Paper MiniROCKET baseline using the separately obtained official GPL code."""
from pathlib import Path
import argparse,importlib.util
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeClassifierCV
from luc_dino.data import load_data,support_ids
from luc_dino.cli import fresh,metrics
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',required=True);p.add_argument('--output',required=True)
    p.add_argument('--official-code',required=True,help='Path to code/minirocket.py at commit 0b1c245d9c9dbc50886f28bc7b32d5d45b5663d6')
    p.add_argument('--seeds',type=int,nargs='+',default=list(range(20)));p.add_argument('--shots',type=int,nargs='+',default=[1,4,16])
    args=p.parse_args()
    from numba import njit
    @njit
    def seed_numba(seed):np.random.seed(seed)
    spec=importlib.util.spec_from_file_location('minirocket',args.official_code);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    x,y,sp,_=load_data(args.config);out=fresh(args.output);rows=[]
    for seed in args.seeds:
        for k in args.shots:
            si=support_ids(y,sp['train'],seed,k);sx=np.ascontiguousarray(x[si],dtype=np.float32)
            seed_numba(seed);params=mod.fit(sx)
            sf=mod.transform(sx,params).astype(np.float64);mean=sf.mean(0);scale=np.linalg.norm(sf-mean,axis=0);scale[scale<1e-12]=1
            clf=RidgeClassifierCV(alphas=np.logspace(-3,3,10)).fit((sf-mean)/scale,y[si])
            for split in ['validation','test']:
                qi=sp[split];parts=[]
                for st in range(0,len(qi),256):
                    qf=mod.transform(np.ascontiguousarray(x[qi[st:st+256]],dtype=np.float32),params).astype(np.float64)
                    parts.append(clf.predict((qf-mean)/scale))
                pred=np.concatenate(parts);np.savez_compressed(out/f'{split}_s{seed}_K{k}.npz',prediction=pred)
                rows.append({'split':split,'seed':seed,'K':k,**metrics(y[qi],pred)})
    pd.DataFrame(rows).to_csv(out/'raw.csv',index=False)
if __name__=='__main__':main()
