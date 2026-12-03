"""Private CPU-only matched-support pilot; no publishing or manuscript changes."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
os.environ['OMP_NUM_THREADS']='6'
os.environ['MKL_NUM_THREADS']='6'
os.environ['OPENBLAS_NUM_THREADS']='6'
from pathlib import Path
import sys,time,json,gc,threading,hashlib,argparse,subprocess
R=Path(__file__).resolve().parent
sys.path.insert(0,'C:/Users/rong/luc-dino-phi-otdr/src')
import numpy as np
import torch,psutil
from threadpoolctl import threadpool_limits,threadpool_info
from luc_dino.data import support_ids
from luc_dino.encoder import load_backbone,encode_images
from luc_dino.views import make_images,VIEWS
from luc_dino.model import fit_pca
from luc_dino.baselines import Small1DCNN,train,normalize
torch.set_num_threads(6);torch.set_num_interop_threads(1);threadpool_limits(6)
torch.use_deterministic_algorithms(True)
WEIGHT=Path('C:/Users/rong/.cache/huggingface/hub/models--timm--vit_small_patch16_dinov3.lvd1689m/snapshots/3bf4720a82ec2066db88137180ff1f83a675cef0/model.safetensors')
proc=psutil.Process()
def dump(path,value):path.write_text(json.dumps(value,indent=2),encoding='utf-8')
def measure(fn):
    gc.collect();baseline=proc.memory_info().rss;peak=[baseline];stop=threading.Event()
    def watch():
        while not stop.wait(.005):peak[0]=max(peak[0],proc.memory_info().rss)
    monitor=threading.Thread(target=watch,daemon=True);monitor.start()
    t=time.perf_counter()
    try:out=fn();seconds=time.perf_counter()-t
    finally:peak[0]=max(peak[0],proc.memory_info().rss);stop.set();monitor.join()
    return out,{'seconds':seconds,'rss_baseline_MiB':baseline/2**20,'rss_peak_MiB':peak[0]/2**20,'rss_increment_MiB':(peak[0]-baseline)/2**20}
def digest(model):
    h=hashlib.sha256()
    for p in model.state_dict().values():h.update(p.detach().contiguous().numpy().tobytes())
    return h.hexdigest()
@torch.inference_mode()
def tokens(model,traces,view):
    return torch.cat([encode_images(model,make_images(traces[i:i+24],view,'cpu')) for i in range(0,len(traces),24)])
@torch.inference_mode()
def prepare(model,sx,sy,seed):
    states={};parts={}
    for vi,v in enumerate(VIEWS):
        t=time.perf_counter();z=tokens(model,sx,v);parts[v+'_encode_s']=time.perf_counter()-t
        t=time.perf_counter();states[v]=[]
        for c in range(6):
            torch.manual_seed(61000+vi*10000+seed*100+40+c)
            states[v].append(fit_pca(z[sy==c].reshape(-1,384)))
        parts[v+'_pca_s']=time.perf_counter()-t
        del z
    return states,parts
@torch.inference_mode()
def luc_predict(model,states,x):
    scores=[]
    for v in VIEWS:
        z=tokens(model,x,v).reshape(-1,384);columns=[]
        for mu,u in states[v]:
            a=z-mu
            columns.append((a.square().sum(1)-(a@u).square().sum(1)).clamp_min(0).sqrt().reshape(-1,144).mean(1))
        scores.append(torch.stack(columns,1))
    return ((2*scores[0]+scores[1])/3).argmin(1).numpy()
@torch.inference_mode()
def cnn_predict(model,x):return model(normalize(torch.from_numpy(x)).unsqueeze(1)).argmax(1).numpy()
def worker(method,seed):
    output=R/f'{method}_seed{seed}.json'
    assert not output.exists(),output
    assert not torch.cuda.is_available()
    cfg=json.loads(Path('C:/Users/rong/phi-otdr-dualview-subspace/local/data.json').read_text(encoding='utf-8'))
    def read():
        x=np.load(cfg['traces'],mmap_mode='r');y=np.load(cfg['labels']);sp=np.load(cfg['split'])
        si=support_ids(y,sp['train'],seed,16);qi=sp['validation'][:120]
        return np.array(x[si],np.float32),y[si].copy(),np.array(x[qi],np.float32),y[qi].copy(),si,qi
    (sx,sy,qx,qy,si,qi),io=measure(read)
    record={'method':method,'seed':seed,'K':16,'threads':6,'device':'cpu','torch':torch.__version__,'support_ids':si.tolist(),'query_ids':qi.tolist(),'data_load':io,'process_id':os.getpid()}
    print(f'{method} seed{seed}: setup',flush=True)
    if method=='LUC-DINO':
        model,record['model_load']=measure(lambda:load_backbone(WEIGHT,'cpu'))
        original=digest(model)
        t=time.perf_counter()
        for view in VIEWS:
            z=tokens(model,sx[:2],view);fit_pca(z.reshape(-1,384))
        del z
        record['warmup_s']=time.perf_counter()-t
        print(f'{method} seed{seed}: preparing 96 supports',flush=True)
        (states,parts),record['preparation']=measure(lambda:prepare(model,sx,sy,seed))
        record['preparation_components']=parts
        run=lambda x:luc_predict(model,states,x)
        record['state_bytes']=sum(a.numel()*a.element_size()+b.numel()*b.element_size() for state in states.values() for a,b in state)
    else:
        t=time.perf_counter();warm=train(Small1DCNN,sx,sy,np.arange(96),seed,16,.001,25,'cpu');del warm
        record['warmup_s']=time.perf_counter()-t
        print(f'{method} seed{seed}: training 900 updates',flush=True)
        model,record['preparation']=measure(lambda:train(Small1DCNN,sx,sy,np.arange(96),seed,16,.001,900,'cpu'))
        model.eval();model.zero_grad(set_to_none=True)
        run=lambda x:cnn_predict(model,x)
        record['state_bytes']=0
    assert all(p.device.type=='cpu' for p in model.parameters())
    record['parameters']=sum(p.numel() for p in model.parameters())
    record['network_bytes']=sum(p.numel()*p.element_size() for p in model.state_dict().values())
    print(f'{method} seed{seed}: preparation {record["preparation"]["seconds"]:.3f}s; measuring inference',flush=True)
    record['inference']={}
    for batch in [1,24]:
        for _ in range(3):run(qx[:batch])
        pred,memory=measure(lambda:run(qx[:batch]))
        times=[]
        for repeat in range(10):
            st=repeat*batch%(120-batch+1);t=time.perf_counter();p=run(qx[st:st+batch]);times.append(time.perf_counter()-t)
            assert p.shape==(batch,) and ((p>=0)&(p<6)).all()
        record['inference'][str(batch)]={'repeats_s':times,'mean_s':float(np.mean(times)),'median_s':float(np.median(times)),'memory':memory}
    predictions=np.concatenate([run(qx[i:i+24]) for i in range(0,120,24)])
    record['sanity_query_correct']=int((predictions==qy).sum())
    if method=='LUC-DINO':
        refpath=R.parent/'dinov3_update_mechanism_20261201/predictions/common_09_12_validation.npz'
        with np.load(refpath) as f:ref=f['predictions'][seed,2,:120]
        record['gpu_reference_agreement_120']=int((ref==predictions).sum())
        record['weights_unchanged']=digest(model)==original
        record['no_gradients']=all(p.grad is None and not p.requires_grad for p in model.parameters())
        assert record['weights_unchanged'] and record['no_gradients']
    record['cuda_initialized']=torch.cuda.is_initialized();assert not record['cuda_initialized']
    record['threadpools']=threadpool_info();record['process_peak_rss_MiB']=proc.memory_info().peak_wset/2**20
    np.savez_compressed(R/f'{method}_seed{seed}_private_predictions.npz',prediction=predictions,query_ids=qi)
    dump(output,record)
    print(f'{method} seed{seed}: complete, single={record["inference"]["1"]["mean_s"]*1000:.2f}ms, batch24={record["inference"]["24"]["mean_s"]:.3f}s',flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument('--method');p.add_argument('--seed',type=int);args=p.parse_args()
    if args.method:worker(args.method,args.seed);return
    assert not list(R.glob('*_seed*.json')),'Use a fresh run directory'
    protocol={'methods':['LUC-DINO','1D-CNN'],'seeds':[0,1,2],'K':16,'supports':96,'query_partition':'first120 stored validation indices, same as GPU resource benchmark','threads':6,'inter_op_threads':1,'cpu':'Intel Core i9-13900K','physical_cores':24,'logical_processors':32,'ram_GiB':psutil.virtual_memory().total/2**30,'precision':'CPU FP32 execution; LUC tokens round-trip FP16 to match cache arithmetic; differs from CUDA autocast','cnn_updates':900,'cnn_lr':.001,'timing':'RAM raw arrays to fitted states, or predictions returned as NumPy; no feature cache; data I/O/model loading/warmup separately reported','memory':'5ms sampled whole-process RSS during each stage; includes Python/runtime, weights and allocator; not isolated tensor RAM or GPU VRAM','query_batch_sizes':[1,24],'query_warmups':3,'query_repeats':10,'model_warmup':'LUC two traces/view and small PCA; CNN25 discarded training updates; both excluded from warmed prep but reported separately','cuda_visible_devices':'','outputs_private':True,'pilot_not_twenty_draw_paper_benchmark':True,'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    protocol['cuda_visible_devices']='-1'
    dump(R/'protocol.json',protocol)
    for seed in range(3):
        for method in (['LUC-DINO','1D-CNN'] if seed%2==0 else ['1D-CNN','LUC-DINO']):
            subprocess.run([sys.executable,'-X','utf8',str(Path(__file__)), '--method',method,'--seed',str(seed)],check=True)
    dump(R/'complete.json',{'runs':6,'finished_at':time.strftime('%Y-%m-%d %H:%M:%S')})
if __name__=='__main__':main()
