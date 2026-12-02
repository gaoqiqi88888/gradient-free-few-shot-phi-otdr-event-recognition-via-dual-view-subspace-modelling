"""Support-fitted PCA and closed-set residual classification; no optimiser."""
import numpy as np
import torch
from .views import VIEWS,make_images
from .encoder import encode_images

SHOTS=(1,2,4,8,16)

def fit_pca(support):
    mean=support.mean(0);centered=support-mean
    q=min(64,len(support)-1,support.shape[1])
    if q<1:return mean,support.new_empty((support.shape[1],0))
    _,singular,basis=torch.pca_lowrank(centered,q=q,center=False,niter=3)
    energy=singular.square();cumulative=energy.cumsum(0)/energy.sum().clamp_min(1e-12)
    rank=min(int(torch.searchsorted(cumulative,torch.tensor(.99,device=support.device)).item())+1,q)
    return mean,basis[:,:rank]

def validate_features(features):
    if set(features)!=set(VIEWS):raise ValueError(f'Required views: {VIEWS}')
    shapes=[tuple(x.shape) for x in features.values()]
    if len(set(shapes))!=1 or len(shapes[0])!=3 or shapes[0][1:]!=(144,384) or shapes[0][0]<1:
        raise ValueError('Both views must have the same nonempty (N,144,384) shape.')
    if any(x.dtype!=torch.float32 or not torch.isfinite(x).all() for x in features.values()):
        raise ValueError('Expected finite FP32 features restored from FP16 caches.')
    if len({x.device for x in features.values()})!=1:raise ValueError('Views must share a device.')

@torch.inference_mode()
def fit_state(features,labels,seed=0,k=16):
    validate_features(features);labels=np.asarray(labels)
    if k not in SHOTS or seed not in range(20):raise ValueError('K must be 1,2,4,8,16; seed must be 0..19.')
    if labels.shape!=(len(features[VIEWS[0]]),) or not np.issubdtype(labels.dtype,np.integer):raise ValueError('Expected aligned integer support labels.')
    classes=sorted(set(labels.tolist()))
    if classes!=list(range(6)) or any(np.count_nonzero(labels==c)!=k for c in classes):raise ValueError('Expected exactly K supports for each class 0..5.')
    state={'classes':classes,'views':{},'seed':seed,'k':k,'format_version':1}
    for vi,view in enumerate(VIEWS):
        state['views'][view]=[]
        for c in classes:
            support=features[view][np.flatnonzero(labels==c)].reshape(-1,384)
            torch.manual_seed(61000+vi*10000+seed*100+SHOTS.index(k)*10+c)
            mean,basis=fit_pca(support)
            state['views'][view].append({'mean':mean,'basis':basis})
    return state

@torch.inference_mode()
def score_features(features,state,rule='proposed'):
    validate_features(features)
    if rule not in ['proposed','equal','log_stft','reshape64','subspacead']:raise ValueError('Unknown scoring rule.')
    scores={}
    for view in VIEWS:
        x=features[view];flat=x.reshape(-1,384);values=[]
        for obj in state['views'][view]:
            z=flat-obj['mean'];residual=z.square().sum(1)-(z@obj['basis']).square().sum(1)
            residual=residual.clamp_min(0).sqrt().reshape(len(x),144)
            values.append(residual.topk(2,dim=1).values.mean(1) if rule=='subspacead' else residual.mean(1))
        scores[view]=torch.stack(values,1)
    fused=(2*scores['log_stft']+scores['reshape64'])/3
    if rule=='equal':fused=(scores['log_stft']+scores['reshape64'])/2
    elif rule in VIEWS:fused=scores[rule]
    elif rule=='subspacead':fused=scores['reshape64']
    classes=torch.tensor(state['classes'],device=fused.device)
    return {'prediction':classes[fused.argmin(1)],'class_scores':fused,'log_stft_scores':scores['log_stft'],'reshape64_scores':scores['reshape64']}

@torch.inference_mode()
def simple_shot(support,labels,query,k):
    """Validation-selected native-DINOv3 readout: UN reshape K1, UN dual otherwise."""
    scores={}
    for view in VIEWS:
        s=support[view].mean(1);q=query[view].mean(1)
        means=torch.stack([s[np.flatnonzero(np.asarray(labels)==c)].mean(0) for c in range(6)])
        scores[view]=torch.cdist(q,means)
    fused=scores['reshape64'] if k==1 else (2*scores['log_stft']+scores['reshape64'])/3
    return fused.argmin(1),fused

@torch.inference_mode()
def predict_batch(traces,backbone,state,device='cpu',rule='proposed'):
    features={v:encode_images(backbone,make_images(traces,v,device)) for v in VIEWS}
    return score_features(features,state,rule)
