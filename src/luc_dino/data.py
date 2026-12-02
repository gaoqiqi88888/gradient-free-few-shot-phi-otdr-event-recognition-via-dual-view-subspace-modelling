"""Read private/user-supplied arrays without distributing them."""
from pathlib import Path
import json
import numpy as np

def load_data(config_path):
    path=Path(config_path).resolve();config=json.loads(path.read_text(encoding='utf-8'))
    paths={k:(path.parent/config[k]).resolve() for k in ('traces','labels','split')}
    x=np.load(paths['traces'],mmap_mode='r',allow_pickle=False)
    y=np.load(paths['labels'],allow_pickle=False)
    with np.load(paths['split'],allow_pickle=False) as f:
        splits={k:f[k].copy() for k in ('train','validation','test')}
    if x.ndim!=2 or x.shape[1]!=4096 or x.dtype!=np.float32:raise ValueError('Expected float32 traces (N,4096).')
    if y.shape!=(len(x),) or not np.issubdtype(y.dtype,np.integer) or set(y.tolist())!=set(range(6)):raise ValueError('Expected six-class integer labels 0..5.')
    ids=np.concatenate(list(splits.values()))
    if not np.issubdtype(ids.dtype,np.integer) or not np.array_equal(np.sort(ids),np.arange(len(x))):raise ValueError('Splits must be disjoint and cover every record once.')
    if any(len(splits[k])==0 for k in splits):raise ValueError('Empty partition.')
    if any(np.count_nonzero(y[splits['train']]==c)<16 for c in range(6)):raise ValueError('Each training class requires at least 16 records for the nested protocol.')
    return x,y,splits,paths

def support_ids(labels,train,seed,k):
    """One RNG per draw, classes sequentially shuffled in stored train order."""
    if seed not in range(20) or k not in [1,2,4,8,16]:raise ValueError('Unsupported seed or K.')
    rng=np.random.default_rng(41000+seed);out=[]
    for c in range(6):
        candidates=train[labels[train]==c].copy();rng.shuffle(candidates)
        out.extend(candidates[:k])
    return np.array(out,dtype=np.int64)
