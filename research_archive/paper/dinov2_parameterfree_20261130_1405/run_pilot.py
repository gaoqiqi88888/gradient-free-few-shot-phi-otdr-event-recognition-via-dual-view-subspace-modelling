from pathlib import Path
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import sys, json, time, hashlib, importlib.util
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score, accuracy_score, balanced_accuracy_score

R = Path(__file__).resolve().parent
P = R.parent
FORMAL = P/'otdr_fewshot_formal_20261115'
EXTRA = P/'photonics_crossview_scope_20261116'
BASE = P/'dualview_only_20261129_1713'
sys.path.insert(0, str(P/'otdr_fewshot_screen_20261115'))
import run_screen as screen

DEVICE = torch.device('cuda:1')
VIEWS = ['log_stft', 'reshape64']
METHODS = ['original', 'ordered_mix', 'grid_mix']
KS = [1, 4, 16]
SEEDS = list(range(5))
CONFIG = json.loads((EXTRA/'protocol.json').read_text(encoding='utf-8'))
ORDERS = CONFIG['formal']['support_orders']

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for data in iter(lambda: f.read(8*1024*1024), b''):
            h.update(data)
    return h.hexdigest()

def save(name, data):
    (R/name).write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')

def support_ids(seed, k):
    return np.array([i for c in range(6) for i in ORDERS[str(seed)][str(c)][:k]], dtype=np.int64)

def original_getter(view):
    i0 = np.load(FORMAL/'features'/f'{view}_indices.npy')
    i1 = np.load(EXTRA/'missing_support_indices.npy')
    x0 = np.load(FORMAL/'features'/f'{view}_mid_f16.npy', mmap_mode='r')
    x1 = np.load(EXTRA/'features'/f'{view}_missing_mid_f16.npy', mmap_mode='r')
    m0 = {int(v):i for i,v in enumerate(i0)}
    m1 = {int(v):i for i,v in enumerate(i1)}
    def get(ids):
        return np.stack([x0[m0[int(i)]] if int(i) in m0 else x1[m1[int(i)]] for i in ids])
    return get

class FixedTokenMixer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.mode = 'original'
        self.view = 'log_stft'
        self.strength = .25
        self.calls = 0

    def forward(self, tokens):
        if self.mode == 'original' or self.strength == 0:
            return tokens
        assert tokens.ndim == 3 and tokens.shape[1:] == (145, 384)
        x = tokens[:, 1:]
        if self.mode == 'ordered_mix' and self.view == 'reshape64':
            left = torch.cat([x[:, :1], x[:, :-1]], dim=1)
            right = torch.cat([x[:, 1:], x[:, -1:]], dim=1)
            local = (left + x + right)/3
        else:
            grid = x.reshape(-1, 12, 12, 384)
            left = torch.cat([grid[:, :, :1], grid[:, :, :-1]], dim=2)
            right = torch.cat([grid[:, :, 1:], grid[:, :, -1:]], dim=2)
            if self.mode == 'ordered_mix':
                local = (left + grid + right)/3
            elif self.mode == 'grid_mix':
                up = torch.cat([grid[:, :1], grid[:, :-1]], dim=1)
                down = torch.cat([grid[:, 1:], grid[:, -1:]], dim=1)
                local = (left + grid + right + up + down)/5
            else:
                raise ValueError(self.mode)
            local = local.reshape_as(x)
        self.calls += 1
        return torch.cat([tokens[:, :1], (1-self.strength)*x + self.strength*local], dim=1)

def tensor_digest(model):
    h = hashlib.sha256()
    for name, value in model.state_dict().items():
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

@torch.inference_mode()
def check_mixer(mixer):
    x = torch.randn(2, 145, 384, device=DEVICE)
    outcomes = []
    for mode in METHODS[1:]:
        for view in VIEWS:
            mixer.mode, mixer.view = mode, view
            mixer.strength = 0
            assert torch.equal(mixer(x), x)
            mixer.strength = .25
            y = mixer(x)
            assert torch.equal(y[:, :1], x[:, :1])
            assert y.shape == x.shape and torch.isfinite(y).all()
            assert not torch.equal(y[:, 1:], x[:, 1:])
            constant = torch.ones_like(x)
            assert torch.equal(mixer(constant), constant)
            outcomes.append({'mode':mode, 'view':view, 'identity_at_zero':True,
                             'cls_unchanged':True, 'constant_preserved':True})
    assert sum(p.numel() for p in mixer.parameters()) == 0
    mixer.mode = 'original'
    return outcomes

@torch.inference_mode()
def extract(ids, traces):
    model = screen.load_backbone(DEVICE)
    assert not any(p.requires_grad for p in model.parameters())
    digest_before = tensor_digest(model)
    mixer = FixedTokenMixer().to(DEVICE)
    checks = check_mixer(mixer)
    # A forward pre-hook changes the actual computation inside the backbone,
    # immediately before its ninth block, without changing pretrained tensors.
    handle = model.blocks[8].register_forward_pre_hook(lambda module, args: (mixer(args[0]),))
    regressions = []
    started = time.time()
    for view in VIEWS:
        mixer.view = view
        get = original_getter(view)
        arrays = {m:np.lib.format.open_memmap(R/'features'/f'{view}_{m}.npy', mode='w+',
                  dtype=np.float16, shape=(len(ids),144,384)) for m in METHODS[1:]}
        for start in range(0,len(ids),24):
            batch_ids = ids[start:start+24]
            images = screen.make_images(traces[batch_ids], view, 168, DEVICE)
            modes = METHODS if start == 0 else METHODS[1:]
            for mode in modes:
                mixer.mode = mode
                with torch.autocast('cuda', dtype=torch.float16):
                    layers = model.get_intermediate_layers(images, n=[8,9,10,11])
                    output = F.normalize(torch.stack(layers).mean(0).float(),dim=-1)
                out = output.cpu().half().numpy()
                assert np.isfinite(out).all()
                if mode == 'original':
                    old = get(batch_ids)
                    diff = float(np.max(np.abs(out.astype(np.float32)-old.astype(np.float32))))
                    regressions.append({'view':view, 'samples':len(batch_ids), 'max_abs_cache_error':diff})
                    assert diff < .002, (view,diff)
                else:
                    arrays[mode][start:start+len(batch_ids)] = out
            if start % 2400 == 0:
                print(f'extract {view} {min(start+24,len(ids))}/{len(ids)} elapsed={time.time()-started:.1f}s',flush=True)
        for array in arrays.values():
            array.flush()
        print(f'extract {view} complete',flush=True)
    handle.remove()
    assert tensor_digest(model) == digest_before
    receipt = {'mixer_checks':checks,'original_cache_regression':regressions,
               'state_digest_before':digest_before,'state_digest_after':tensor_digest(model),
               'pretrained_parameter_count':sum(p.numel() for p in model.parameters()),
               'added_parameter_count':0,'internal_hook_calls':mixer.calls,'seconds':time.time()-started,
               'location':'before model.blocks[8]','gradient_updates':0}
    save('extraction_receipt.json',receipt)
    del model, arrays
    torch.cuda.empty_cache()

def metrics(y,p):
    return {'macro_f1':float(f1_score(y,p,labels=list(range(6)),average='macro',zero_division=0)),
            'accuracy':float(accuracy_score(y,p)),
            'balanced_accuracy':float(balanced_accuracy_score(y,p))}

@torch.inference_mode()
def evaluate(ids, splits, labels):
    lookup = {int(v):i for i,v in enumerate(ids)}
    rows, checks, states = [], [], []
    allscores = {}
    started = time.time()
    for method in METHODS:
        for vi,view in enumerate(VIEWS):
            if method == 'original':
                get = original_getter(view)
            else:
                mm = np.load(R/'features'/f'{view}_{method}.npy',mmap_mode='r')
                def get(v):
                    return np.asarray(mm[[lookup[int(i)] for i in v]])
            queries = {s:torch.from_numpy(get(splits[s]).astype(np.float32)).to(DEVICE) for s in ['validation','test']}
            scores = {s:np.empty((5,3,len(q),6),np.float32) for s,q in queries.items()}
            for seed in SEEDS:
                for ki,k in enumerate(KS):
                    support = support_ids(seed,k)
                    xx = torch.from_numpy(get(support).astype(np.float32)).to(DEVICE)
                    for c in range(6):
                        x = xx[labels[support] == c].reshape(-1,384)
                        mu = x.mean(0)
                        z = x-mu
                        # Match the original five-K indexing, not this pilot's three-K indexing.
                        original_ki = [1,2,4,8,16].index(k)
                        torch.manual_seed(61000+vi*10000+seed*100+original_ki*10+c)
                        _,sv,basis = torch.pca_lowrank(z,q=64,center=False,niter=3)
                        energy = sv.square()
                        rank = min(int(torch.searchsorted(energy.cumsum(0)/energy.sum(),torch.tensor(.99,device=DEVICE)))+1,64)
                        basis = basis[:,:rank]
                        states.append({'method':method,'view':view,'seed':seed,'shot':k,'class_id':c,'rank':rank})
                        for split,q in queries.items():
                            for start in range(0,len(q),96):
                                zz = q[start:start+96].reshape(-1,384)-mu
                                dist = (zz.square().sum(1)-(zz@basis).square().sum(1)).clamp_min(0).sqrt()
                                scores[split][seed,ki,start:start+96,c] = dist.reshape(-1,144).mean(1).cpu().numpy()
                print(f'score {method}/{view} seed={seed} elapsed={time.time()-started:.1f}s',flush=True)
            for split,value in scores.items():
                assert np.isfinite(value).all()
                if method == 'original':
                    with np.load(BASE/'scores'/f'{split}_{view}.npz') as old:
                        assert np.array_equal(old['query_indices'],splits[split])
                        target = old['pca_raw'][:5,[0,2,4]]
                        err = float(np.max(np.abs(target-value)))
                        assert err < 2e-5, (view,split,err)
                        checks.append({'view':view,'split':split,'max_abs_score_error':err})
                        # The baseline is the exact published cache, after independent regression.
                        value = target.copy()
                allscores[(method,view,split)] = value
                np.savez_compressed(R/'scores'/f'{method}_{view}_{split}.npz',scores=value,query_indices=splits[split])
            del queries,xx
            torch.cuda.empty_cache()
    for split in ['validation','test']:
        y = labels[splits[split]]
        predictions = {}
        for method in METHODS:
            a = allscores[(method,VIEWS[0],split)]
            b = allscores[(method,VIEWS[1],split)]
            pred = ((a+b+a)/3).argmin(-1).astype(np.int8)
            predictions[method] = pred
            if method == 'original':
                with np.load(BASE/'predictions'/f'{split}.npz') as prior:
                    assert np.array_equal(pred,prior['view__dual_2to1'][:5,[0,2,4]])
            for seed in SEEDS:
                for ki,k in enumerate(KS):
                    rows.append({'split':split,'method':method,'seed':seed,'shot':k,**metrics(y,pred[seed,ki])})
        np.savez_compressed(R/'predictions'/f'{split}.npz',query_indices=splits[split],query_labels=y,shots=KS,seeds=SEEDS,**predictions)
    df = pd.DataFrame(rows)
    df.to_csv(R/'reports/raw.csv',index=False)
    summary = df.groupby(['split','method','shot'])[['macro_f1','accuracy','balanced_accuracy']].agg(['mean','std']).reset_index()
    summary.columns = ['_'.join(v).rstrip('_').replace('_std','_sd') for v in summary.columns]
    summary.to_csv(R/'reports/summary.csv',index=False)
    paired = []
    for split in ['validation','test']:
        for k in KS:
            base = df[(df.split==split)&(df.shot==k)&(df.method=='original')].sort_values('seed')
            for method in METHODS[1:]:
                alt = df[(df.split==split)&(df.shot==k)&(df.method==method)].sort_values('seed')
                delta = 100*(alt.macro_f1.to_numpy()-base.macro_f1.to_numpy())
                paired.append({'split':split,'shot':k,'method':method,'mean_gain_pp':delta.mean(),
                               'sd_gain_pp':delta.std(ddof=1),'positive_draws':int((delta>0).sum()),'draws':5})
    pd.DataFrame(paired).to_csv(R/'reports/paired.csv',index=False)
    pd.DataFrame(states).to_csv(R/'reports/pca_ranks.csv',index=False)
    save('baseline_regression.json',checks)
    print(summary.to_string(index=False),flush=True)
    return len(rows)

def main():
    started = time.time()
    for name in ['features','scores','predictions','reports']:
        (R/name).mkdir(exist_ok=True)
    torch.set_num_threads(6)
    torch.cuda.set_device(DEVICE)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    labels = np.load(CONFIG['data']['labels'])
    splits = np.load(CONFIG['data']['split'])
    traces = np.load(CONFIG['data']['traces'],mmap_mode='r')
    support_union = np.unique(np.concatenate([support_ids(s,16) for s in SEEDS]))
    assert set(support_union.tolist()) <= set(splits['train'].tolist())
    assert not np.intersect1d(splits['validation'],splits['test']).size
    assert not np.intersect1d(support_union,np.concatenate([splits['validation'],splits['test']])).size
    for s in SEEDS:
        for k in KS:
            assert np.array_equal(np.bincount(labels[support_ids(s,k)],minlength=6),np.full(6,k))
    ids = np.unique(np.concatenate([support_union,splits['validation'],splits['test']]))
    np.save(R/'features/indices.npy',ids)
    sources = [Path(__file__),R/'protocol.md',Path(screen.__file__),screen.WEIGHT_PATH,
               EXTRA/'protocol.json',Path(CONFIG['data']['labels']),Path(CONFIG['data']['split'])]
    hashes = {str(p):sha(p) for p in sources}
    save('source_hashes.json',hashes)
    save('protocol.json',{'methods':METHODS,'shots':KS,'seeds':SEEDS,'strength':.25,'insert_before_block_zero_based':8,
                         'data':CONFIG['data'],'support_ids':{f'{s}_{k}':support_ids(s,k).tolist() for s in SEEDS for k in KS},
                         'feature_count':len(ids),'parameter_updates':0,'selection':'all predefined configurations reported'})
    extract(ids,traces)
    count = evaluate(ids,splits,labels)
    assert all(sha(p)==value for p,value in hashes.items())
    feature_hashes = {p.name:sha(p) for p in (R/'features').glob('*.npy')}
    save('feature_hashes.json',feature_hashes)
    save('completion.json',{'status':'complete','evaluations':count,'gradient_updates':0,'new_trainable_parameters':0,
                            'source_files_unchanged':True,'device':str(DEVICE),'gpu':torch.cuda.get_device_name(DEVICE),
                            'torch':torch.__version__,'seconds':time.time()-started,'scope':'closed-set exploratory pilot; five matched support draws'})
    print('COMPLETE',round(time.time()-started,1),flush=True)

if __name__ == '__main__':
    main()
