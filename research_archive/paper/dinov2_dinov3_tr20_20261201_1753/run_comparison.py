"""Frozen backbone x temporal bias comparison under the locked manuscript protocol."""
from pathlib import Path
import os, sys, json, time, hashlib, importlib.util, gc, math
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import timm
from safetensors.torch import load_file
from scipy import stats
from sklearn.metrics import f1_score, accuracy_score, balanced_accuracy_score
from threadpoolctl import threadpool_limits

R = Path(__file__).resolve().parent
P = R.parent
spec = importlib.util.spec_from_file_location('historical_attention', P/'otdr_time_attention_20261130_1513/run_attention.py')
a = importlib.util.module_from_spec(spec); spec.loader.exec_module(a)
D = torch.device('cuda:1')
LOCK = P/'tr20_reconstruction_20261201/protocol.json'
HIST = json.loads(LOCK.read_text(encoding='utf-8'))
SEEDS = list(range(20)); KS = [1, 2, 4, 8, 16]
VIEWS = ['log_stft', 'reshape64']
METHODS = ['dinov2', 'dinov2_tr', 'dinov3', 'dinov3_tr']
SUPPORT = np.unique(np.concatenate([HIST['support_ids'][f'{s}_16'] for s in SEEDS]))
LOOKUP = {int(v): i for i, v in enumerate(SUPPORT)}
PARTS = {'support': SUPPORT, 'validation': a.SPLITS['validation'], 'test': a.SPLITS['test']}
WEIGHT = Path('C:/Users/rong/.cache/huggingface/hub/models--timm--vit_small_patch16_dinov3.lvd1689m/snapshots/3bf4720a82ec2066db88137180ff1f83a675cef0/model.safetensors')
START = time.time()

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8*1024*1024), b''): h.update(b)
    return h.hexdigest()

def dump(name, value):
    (R/name).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')

def progress(stage, **kwargs):
    value = dict(stage=stage, elapsed_seconds=round(time.time()-START, 1), **kwargs)
    dump('progress.json', value); print(json.dumps(value), flush=True)

def ids(seed, k): return np.array(HIST['support_ids'][f'{seed}_{k}'], dtype=np.int64)
def feature(method, part, view): return R/'features'/f'{method}_{part}_{view}.npy'

def scorepath(method, split, view):
    if method.startswith('dinov2'):
        tag = 'time_100' if method.endswith('_tr') else 'native'
        return P/'entmax20_20261201/scores'/f'{split}_{view}_{tag}.npz'
    return R/'scores'/f'{method}_{split}_{view}.npz'

def membership(n, size, patch):
    z = F.interpolate(torch.eye(n, dtype=torch.float64)[:, None], size=size, mode='linear', align_corners=False)[:, 0]
    return z.reshape(n, 12, patch).mean(-1).T.contiguous()

def geometry(size, patch, prefix):
    w = membership(64, size, patch)
    reshape = torch.einsum('ri,cj->rcij', w, w).reshape(144, 4096)
    wt = membership(129, size, patch)
    frame = torch.zeros(129, 4096, dtype=torch.float64)
    hann = torch.hann_window(128, dtype=torch.float64).square(); hann /= hann.sum()
    for j in range(129):
        ix = torch.arange(128)+j*32-64
        ix = torch.where(ix < 0, -ix, ix); ix = torch.where(ix > 4095, 8190-ix, ix)
        frame[j].scatter_add_(0, ix, hann)
    stft = (wt@frame)[None].repeat(12, 1, 1).reshape(144, 4096)
    bank = {}
    for view, mass in zip(VIEWS, [stft, reshape]):
        assert torch.allclose(mass.sum(1), torch.ones(144, dtype=torch.float64), atol=1e-12)
        bias = a.normalize_bias(torch.cdist(mass.cumsum(1), mass.cumsum(1), p=1))
        full = torch.zeros(144+prefix, 144+prefix)
        full[prefix:, prefix:] = bias.float()
        assert torch.equal(full, full.T) and not full[:prefix].any() and not full[:, :prefix].any()
        assert not full.diag().any()
        np.savez_compressed(R/'geometry'/f'{size}_{view}.npz', mass=mass.numpy(), bias=full.numpy())
        bank[view] = full.to(D)
    return bank

def raw_readout(layers):
    # Match historical raw-layer mean then token L2. Under AMP these residual
    # block outputs and their mean remain FP32; only the stored cache is FP16.
    return F.normalize(torch.stack(layers).mean(0).float(), dim=-1)

@torch.inference_mode()
def audit_dinov2():
    if (R/'checks/dinov2_replay.json').exists(): return
    model = a.screen.load_backbone(D)
    before = a.old.tensor_digest(model)
    banks = geometry(168, 14, 1)
    attn = model.blocks[11].attn; native = attn.forward
    state = {'mask': None}
    def wrapped(x, *args, **kwargs):
        assert kwargs.get('attn_mask') is None
        if state['mask'] is not None: kwargs['attn_mask'] = state['mask'].to(x.dtype)
        return native(x, *args, **kwargs)
    checks = []
    root = P/'reshape_grid20_20261130/features'
    for part, ix in PARTS.items():
        assert np.array_equal(ix, np.load(root/part/'indices.npy'))
        for view in VIEWS:
            for start in [0, len(ix)//24*24]:
                batch = ix[start:start+24]
                if not len(batch): continue
                im = a.screen.make_images(a.TRACES[batch], view, 168, D)
                for method, tag in [('dinov2', 'native'), ('dinov2_tr', 'time_100')]:
                    state['mask'] = banks[view] if method.endswith('_tr') else None
                    attn.forward = wrapped
                    with torch.autocast('cuda', dtype=torch.float16):
                        out = raw_readout(model.get_intermediate_layers(im, n=[8, 9, 10, 11], norm=False))
                    ref = np.load(root/part/f'{view}_{tag}.npy', mmap_mode='r')[start:start+len(batch)]
                    error = float(np.abs(out.cpu().half().numpy().astype(np.float32)-np.asarray(ref, np.float32)).max())
                    assert error < 1e-5, (part, view, method, error)
                    checks.append(dict(part=part, view=view, method=method, start=start, max_error=error))
    attn.forward = native
    after = a.old.tensor_digest(model)
    assert before == after and all(p.grad is None and not p.requires_grad for p in model.parameters())
    dump('checks/dinov2_replay.json', dict(weight_before=before, weight_after=after, checks=checks))
    del model; gc.collect(); torch.cuda.empty_cache()
    progress('dinov2_forward_cache_audit_passed', checks=len(checks))

@torch.inference_mode()
def extract_dinov3():
    if (R/'checks/dinov3_extraction.json').exists(): return
    model = timm.create_model('vit_small_patch16_dinov3', pretrained=False, num_classes=0,
                              img_size=192, dynamic_img_size=True)
    model.load_state_dict(load_file(str(WEIGHT)), strict=True)
    model.eval().to(D)
    for p in model.parameters(): p.requires_grad_(False)
    before = a.old.tensor_digest(model)
    assert len(model.blocks) == 12 and model.num_prefix_tokens == 5
    banks = geometry(192, 16, 5)
    attn = model.blocks[11].attn; native = attn.forward
    state = {'mask': None, 'calls': 0}
    capture = {}
    def capture_input(mod, args, kwargs): capture.update(args=args, kwargs=kwargs)
    hook = model.blocks[11].register_forward_pre_hook(capture_input, with_kwargs=True)
    def wrapped(x, *args, **kwargs):
        assert kwargs.get('attn_mask') is None and not kwargs.get('is_causal', False)
        if state['mask'] is not None:
            kwargs['attn_mask'] = state['mask'].to(x.dtype); state['calls'] += 1
        return native(x, *args, **kwargs)
    checks = []
    for part, ix in PARTS.items():
        for view in VIEWS:
            receipt = R/'checks'/f'extract_{part}_{view}.json'
            if receipt.exists():
                checks.extend(json.loads(receipt.read_text())['checks']); continue
            arrays = {m: np.lib.format.open_memmap(feature(m, part, view), mode='w+', dtype=np.float16,
                      shape=(len(ix), 144, 384)) for m in ['dinov3', 'dinov3_tr']}
            local = []; started = time.time()
            for start in range(0, len(ix), 24):
                batch = ix[start:start+24]
                im = a.screen.make_images(a.TRACES[batch], view, 192, D)
                with torch.autocast('cuda', dtype=torch.float16):
                    attn.forward = native
                    layers = model.forward_intermediates(im, indices=[8, 9, 10, 11], norm=False,
                                          output_fmt='NLC', intermediates_only=True)
                    args, kwargs = capture['args'], capture['kwargs']
                    out = raw_readout(layers)
                    attn.forward = wrapped
                    if start == 0:
                        state['mask'] = torch.zeros_like(banks[view])
                        identity = model.blocks[11](*args, **kwargs)[:, 5:]
                        zeroerr = float((identity-layers[-1]).abs().max()); assert zeroerr < 1e-5
                    state['mask'] = banks[view]
                    last = model.blocks[11](*args, **kwargs)[:, 5:]
                    tr = raw_readout([*layers[:3], last])
                    if start == 0:
                        direct = model.forward_intermediates(im, indices=[8, 9, 10, 11], norm=False,
                                              output_fmt='NLC', intermediates_only=True)
                        prefixerr = max(float((x-y).abs().max()) for x, y in zip(layers[:3], direct[:3]))
                        fullerr = float((tr-raw_readout(direct)).abs().max())
                        change = float((tr-out).abs().max())
                        assert prefixerr == 0 and fullerr < 1e-6 and change > 1e-5
                        local.append(dict(part=part, view=view, zero_mask_error=zeroerr,
                                          first_three_layers_error=prefixerr, full_forward_error=fullerr,
                                          tr_change=change, prefix_tokens=5,
                                          native_rope_passed=kwargs.get('rope') is not None))
                        assert local[-1]['native_rope_passed']
                for method, value in [('dinov3', out), ('dinov3_tr', tr)]:
                    assert value.shape == (len(batch), 144, 384) and torch.isfinite(value).all()
                    arrays[method][start:start+len(batch)] = value.cpu().half().numpy()
                if start % 1200 == 0: progress('extract_dinov3_pair', part=part, view=view, records=min(start+24,len(ix)), total=len(ix))
            for arr in arrays.values(): arr.flush()
            del arrays
            dump(str(receipt.relative_to(R)), dict(checks=local, seconds=time.time()-started, records=len(ix)))
            checks.extend(local)
    attn.forward = native; hook.remove()
    after = a.old.tensor_digest(model)
    assert before == after and all(not p.requires_grad and p.grad is None for p in model.parameters())
    dump('checks/dinov3_extraction.json', dict(checks=checks, weight_before=before, weight_after=after,
          checkpoint_sha256=sha(WEIGHT), parameters=sum(p.numel() for p in model.parameters()),
          mask_calls=state['calls'], neural_updates=0, trainable_parameters=0))
    del model; gc.collect(); torch.cuda.empty_cache()

@torch.inference_mode()
def score_dinov3():
    for vi, view in enumerate(VIEWS):
        for method in ['dinov3', 'dinov3_tr']:
            support = np.load(feature(method, 'support', view), mmap_mode='r')
            models = {}; ranks = []
            for seed in SEEDS:
                for ki, k in enumerate(KS):
                    statepath = R/'models'/f'{method}_{view}_{seed}_{k}.pt'
                    if statepath.exists():
                        states = torch.load(statepath, weights_only=True, map_location=D)
                    else:
                        si = ids(seed, k)
                        sx = torch.tensor(np.array(support[[LOOKUP[int(i)] for i in si]], dtype=np.float32), device=D)
                        states = []
                        for cls in range(6):
                            torch.manual_seed(61000+vi*10000+seed*100+ki*10+cls)
                            mu, basis, _ = a.screen.fit_pca(sx[a.Y[si] == cls].reshape(-1,384), .99, 64)
                            states.append(dict(mu=mu, u=basis))
                        torch.save([{n: t.cpu() for n,t in state.items()} for state in states], statepath)
                    models[seed,k] = states
                    for cls, state in enumerate(states): ranks.append(dict(seed=seed, shot=k, cls=cls, rank=state['u'].shape[1]))
            dump(f'checks/ranks_{method}_{view}.json', ranks)
            for split in ['validation', 'test']:
                dest = scorepath(method, split, view)
                if dest.exists(): continue
                qi = PARTS[split]
                q = torch.tensor(np.array(np.load(feature(method, split, view), mmap_mode='r'), dtype=np.float32), device=D)
                out = np.empty((20,5,len(qi),6), np.float32)
                for seed in SEEDS:
                    for ki,k in enumerate(KS):
                        for cls,state in enumerate(models[seed,k]):
                            mu, basis = state['mu'], state['u']
                            for start in range(0,len(q),96):
                                z = q[start:start+96].reshape(-1,384)-mu
                                residual = (z.square().sum(1)-(z@basis).square().sum(1)).clamp_min(0).sqrt()
                                if seed==0 and ki==0 and cls==0 and start==0:
                                    explicit = (z-(z@basis)@basis.T).norm(dim=1)
                                    assert (residual-explicit).abs().max() < 2e-4
                                out[seed,ki,start:start+96,cls] = residual.reshape(-1,144).mean(1).cpu().numpy()
                    if seed%4==3: progress('score', method=method, view=view, split=split, completed_draws=seed+1, total=20)
                assert np.isfinite(out).all()
                np.savez_compressed(dest, scores=out, query_indices=qi, query_labels=a.Y[qi], seeds=SEEDS, shots=KS)
                del q, out; gc.collect(); torch.cuda.empty_cache()
            del models; gc.collect(); torch.cuda.empty_cache()

def holm(values):
    values=np.asarray(values); order=np.argsort(values); out=np.empty(len(values))
    out[order]=np.minimum(1,np.maximum.accumulate(values[order]*(len(values)-np.arange(len(values)))))
    return out

def analyze():
    rows=[]; perclass=[]; provenance=[]; replay=[]
    for split in ['validation','test']:
        qi=PARTS[split]; y=a.Y[qi]; predictions={}
        for method in METHODS:
            views=[]
            for view in VIEWS:
                path=scorepath(method,split,view)
                with np.load(path) as z:
                    assert np.array_equal(z['query_indices'],qi)
                    assert np.array_equal(z['seeds'],SEEDS) and np.array_equal(z['shots'],KS)
                    views.append(z['scores'].copy())
                provenance.append(dict(method=method, split=split, view=view, path=str(path), sha256=sha(path), reused=method.startswith('dinov2')))
            pred=((2*views[0]+views[1])/3).argmin(-1).astype(np.int8)
            predictions[method]=pred
            if method.startswith('dinov2'):
                tag='time_100' if method.endswith('_tr') else 'native'
                with np.load(P/'entmax20_20261201'/f'predictions_{split}.npz') as z: assert np.array_equal(pred,z[tag])
                if tag=='time_100':
                    with np.load(P/'tr20_reconstruction_20261201/predictions'/f'{split}.npz') as z: assert np.array_equal(pred,z['TR-DINO'])
                replay.append(dict(split=split,method=method,exact=True,predictions=int(pred.size)))
            for seed in SEEDS:
                for ki,k in enumerate(KS):
                    pr=pred[seed,ki]; cm=np.bincount(y*6+pr,minlength=36).reshape(6,6); tp=cm.diagonal()
                    rows.append(dict(split=split,method=method,seed=seed,shot=k,macro_f1=100*f1_score(y,pr,average='macro'),
                                     accuracy=100*accuracy_score(y,pr),balanced_accuracy=100*balanced_accuracy_score(y,pr)))
                    for c, name in enumerate(a.CFG['data']['class_names']):
                        perclass.append(dict(split=split,method=method,seed=seed,shot=k,cls=name,
                            f1=200*tp[c]/(cm.sum(0)[c]+cm.sum(1)[c]),recall=100*tp[c]/cm.sum(1)[c]))
        np.savez_compressed(R/'predictions'/f'{split}.npz',query_indices=qi,query_labels=y,seeds=SEEDS,shots=KS,**predictions)
    df=pd.DataFrame(rows); df.to_csv(R/'reports/raw.csv',index=False)
    summary=df.groupby(['split','method','shot']).agg(macro_f1_mean=('macro_f1','mean'),macro_f1_sd=('macro_f1','std'),
            accuracy_mean=('accuracy','mean'),accuracy_sd=('accuracy','std'),balanced_accuracy_mean=('balanced_accuracy','mean'),
            balanced_accuracy_sd=('balanced_accuracy','std')).reset_index()
    summary.to_csv(R/'reports/summary.csv',index=False)
    pc=pd.DataFrame(perclass);pc.to_csv(R/'reports/per_class_raw.csv',index=False)
    pc.groupby(['split','method','shot','cls'])[['f1','recall']].agg(['mean','std']).to_csv(R/'reports/per_class_summary.csv')
    pairs=[]
    for split in ['validation','test']:
        for family,shots in [('primary_K16',[16]),('secondary_K1_2_4_8',[1,2,4,8])]:
            items=[];diffs=[]
            for k in shots:
                sub=df[(df.split==split)&(df.shot==k)]
                vec=lambda m:sub[sub.method==m].sort_values('seed').macro_f1.to_numpy()
                v2,v2tr,v3,v3tr=[vec(m) for m in METHODS]
                contrasts=[('DINOv3 minus DINOv2',v3-v2),('TR within DINOv2',v2tr-v2),
                           ('TR within DINOv3',v3tr-v3),('DINOv3+TR minus DINOv2+TR',v3tr-v2tr),
                           ('TR effect interaction (v3 minus v2)',(v3tr-v3)-(v2tr-v2))]
                for name,d in contrasts:
                    half=stats.t.ppf(.975,19)*stats.sem(d)
                    pt=float(stats.ttest_1samp(d,0).pvalue) if d.std()>0 else (1. if d.mean()==0 else 0.)
                    items.append(dict(split=split,family=family,shot=k,contrast=name,gain_pp=float(d.mean()),
                        ci_low=float(d.mean()-half),ci_high=float(d.mean()+half),positive_draws=int((d>0).sum()),p_t=pt))
                    diffs.append(d)
            diff=np.array(diffs); obs=np.abs(diff.mean(1)); counts=np.zeros(len(items),np.int64)
            with threadpool_limits(limits=2):
                for start in range(0,2**20,8192):
                    signs=2*((np.arange(start,start+8192,dtype=np.uint32)[:,None]>>np.arange(20,dtype=np.uint32))&1).astype(float)-1
                    counts+=(np.abs(signs@diff.T/20)>=obs[None]-1e-12).sum(0)
            ps=counts/2**20; ph=holm(ps);pt=holm([x['p_t'] for x in items])
            for i,item in enumerate(items): item.update(p_t_holm=float(pt[i]),p_sign_flip=float(ps[i]),p_sign_flip_holm=float(ph[i]),family_size=len(items))
            pairs.extend(items)
    pd.DataFrame(pairs).to_csv(R/'reports/paired.csv',index=False)
    dump('checks/dinov2_prediction_replay.json',replay)
    dump('score_provenance.json',provenance)
    progress('analysis_complete',evaluations=len(rows))

def setup():
    for folder in ['features','geometry','checks','models','scores','reports','predictions']:(R/folder).mkdir(exist_ok=True)
    torch.set_num_threads(6);torch.cuda.set_device(D)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.benchmark=False
    for seed in SEEDS:
        for k in KS:
            ix=ids(seed,k)
            assert len(np.unique(ix))==6*k and np.isin(ix,PARTS['support']).all() and np.isin(ix,a.SPLITS['train']).all()
            assert np.array_equal(a.Y[ix],np.repeat(np.arange(6),k))
            assert np.array_equal(ix,a.old.support_ids(seed,k))
    if not (R/'protocol.json').exists():
        dump('protocol.json',dict(created_unix=time.time(),source_protocol=str(LOCK),source_protocol_sha256=sha(LOCK),
          data=HIST['data'],seeds=SEEDS,shots=KS,support_ids=HIST['support_ids'],support_union=len(SUPPORT),methods=METHODS,
          views=VIEWS,image_sizes={'dinov2':168,'dinov3':192},patch_sizes={'dinov2':14,'dinov3':16},patch_tokens=144,dimension=384,
          readout='Raw block outputs 8,9,10,11 (zero based), before final norm; FP32 residual outputs and mean under FP16 autocast, then FP32 L2 and FP16 cache. Exclude CLS and register tokens. No per-layer L2.',
          tr='Last block only; lambda=1; additive negative normalised source-index CDF distance on patch-patch logits; zero CLS/register rows and columns. Native RoPE and all pretrained weights retained.',
          pca='FP32; cap64; niter3;99% truncated-spectrum energy; RNG61000+view*10000+seed*100+Kindex*10+class',
          score='Uncalibrated mean patch residual; STFT:reshape2:1, no fitted view scaling',neural_updates=0,
          statistics='K16 primary 5 paired contrasts including interaction; remaining4K20 contrasts secondary. Holm within each family/partition. Paired t unadjusted95%CI and exact2^20 two-sided signflip separately corrected.',
          selection='No new selection or hyperparameter search. Fixed historical20 supports/test; exploratory repeated-split evidence, not new independent acquisitions.',
          reuse='DINOv2/native and TR per-view scores reused after forward-cache checks and exact full prediction replay; DINOv3 and DINOv3+TR newly extracted/fitted/evaluated.',
          exclusions='Closed-set six-class classification only. No new unknown-event or resource comparison. Manuscript unchanged.',
          checkpoint=str(WEIGHT),checkpoint_sha256=sha(WEIGHT),gpu=str(D),torch=torch.__version__,timm=timm.__version__,script_sha256=sha(__file__)))
    else:
        prior=json.loads((R/'protocol.json').read_text())
        assert prior['source_protocol_sha256']==sha(LOCK) and prior['script_sha256']==sha(__file__)

def main():
    setup()
    if (R/'completion.json').exists():
        print('Already complete; no overwrite.',flush=True);return
    audit_dinov2(); extract_dinov3(); score_dinov3(); analyze()
    dump('computation_complete.json',dict(status='computed_pending_independent_metric_check',seconds=time.time()-START,
         evaluations=800,reused_evaluations=400,new_evaluations=400,neural_updates=0))
    progress('computation_finished')

if __name__=='__main__': main()
