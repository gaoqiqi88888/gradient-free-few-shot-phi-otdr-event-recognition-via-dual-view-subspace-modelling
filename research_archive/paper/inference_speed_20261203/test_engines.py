"""Fixed-shape deployment experiments; local artifacts only."""
from pathlib import Path
import sys,time,json,gc,argparse,warnings
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R/'runtime'))
import test_speed as b
import torch,numpy as np
from luc_dino.encoder import load_backbone,encode_images
from luc_dino.views import make_images,VIEWS
from threadpoolctl import threadpool_limits
class ExportEncoder(torch.nn.Module):
    def __init__(self,model):super().__init__();self.model=model
    def forward(self,images):
        layers=self.model.forward_intermediates(images,indices=[8,9,10,11],norm=False,output_fmt='NLC',intermediates_only=True)
        z=torch.nn.functional.normalize(torch.stack(layers).mean(0).float(),dim=-1)
        return z.half().float()
@torch.inference_mode()
def ov_run():
    import openvino as ov
    x,y,sp,qi=b.data();qx=np.array(x[qi]);tx=qx[np.arange(0,120,10)]
    state=torch.load(R/'state_cpu_private.pt',weights_only=True);packed=b.pack(state)
    reference=np.load(R/'reference_cpu_private.npy')
    model=load_backbone(b.WEIGHT,'cpu');wrapper=ExportEncoder(model).eval()
    example=torch.cat([make_images(qx[:1],v,'cpu') for v in VIEWS])
    st=time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        traced=torch.jit.trace(wrapper,example,check_trace=False,strict=False)
        converted=ov.convert_model(traced,example_input=example)
    conversion=time.perf_counter()-st
    ov.save_model(converted,R/'encoder_private.xml',compress_to_fp16=False)
    b.dump('openvino_conversion.json',{'version':ov.__version__,'conversion_s':conversion,'warnings':list(set(str(x.message) for x in caught)),'input_shape':list(example.shape),'LUC_and_four_layer_readout_included':True,'model_weights_FP32':True})
    core=ov.Core();rows=[]
    for threads in [1,2,4,6,8]:
        torch.set_num_threads(threads);threadpool_limits(threads)
        st=time.perf_counter()
        compiled=core.compile_model(converted,'CPU',{'INFERENCE_PRECISION_HINT':'f32','PERFORMANCE_HINT':'LATENCY','INFERENCE_NUM_THREADS':threads,'NUM_STREAMS':1})
        compile_s=time.perf_counter()-st
        def predict(xx):
            images=torch.cat([make_images(xx,v,'cpu') for v in VIEWS]).numpy()
            z=torch.from_numpy(np.array(compiled(images)[0],copy=True))
            return b.vector_score({VIEWS[0]:z[:1],VIEWS[1]:z[1:]},packed).numpy()
        metrics=b.measure(lambda i:predict(tx[i:i+1]),'cpu')
        got=np.concatenate([predict(qx[i:i+1]) for i in range(120)])
        rows.append({'engine':'OpenVINO FP32','threads':threads,'compile_s':compile_s,**metrics,'prediction_agreements':int((got.argmin(1)==reference.argmin(1)).sum()),'query_count':120,'max_score_abs_error':float(abs(got-reference).max())})
        b.dump('openvino_rows.json',rows)
        print('OpenVINO',threads,round(metrics['median_ms'],3),'ms',rows[-1]['prediction_agreements'],'/120',flush=True)
        del compiled;gc.collect()
@torch.inference_mode()
def graph_run():
    device='cuda:1';torch.cuda.set_device(device)
    x,y,sp,qi=b.data();qx=np.array(x[qi]);tx=qx[np.arange(0,120,10)]
    state=torch.load(R/'state_gpu_private.pt',map_location=device,weights_only=True);packed=b.pack(state)
    model=load_backbone(b.WEIGHT,device)
    reference=np.load(R/'reference_gpu_private.npy')
    # Native dynamic RoPE recreates CPU coordinates; cache identical fixed-grid output.
    import types
    original_get_embed=model.rope.get_embed
    rope=original_get_embed(shape=(12,12)).detach()
    assert torch.equal(rope,original_get_embed(shape=(12,12)))
    def fixed_embed(self,shape=None,dtype=None):
        if shape is not None and tuple(shape)!=(12,12):raise ValueError('Fixed192px graph only')
        return rope if dtype is None else rope.to(dtype=dtype)
    model.rope.get_embed=types.MethodType(fixed_embed,model.rope)
    images=torch.cat([make_images(qx[:1],v,device) for v in VIEWS])
    stream=torch.cuda.Stream(device=device);stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        for _ in range(5):
            z=encode_images(model,images);scores=b.vector_score({VIEWS[0]:z[:1],VIEWS[1]:z[1:]},packed)
    torch.cuda.current_stream(device).wait_stream(stream)
    graph=torch.cuda.CUDAGraph();st=time.perf_counter()
    with torch.cuda.graph(graph,stream=stream):
        z=encode_images(model,images);scores=b.vector_score({VIEWS[0]:z[:1],VIEWS[1]:z[1:]},packed)
    b.sync(device);compile_s=time.perf_counter()-st
    def predict(xx):
        im=torch.cat([make_images(xx,v,device) for v in VIEWS]);images.copy_(im)
        graph.replay();return scores.cpu().numpy()
    metrics=b.measure(lambda i:predict(tx[i:i+1]),device)
    got=np.concatenate([predict(qx[i:i+1]) for i in range(120)])
    row={'engine':'CUDA graph, fused views + vector score','fixed_rope_exact_before_capture':True,'capture_s':compile_s,**metrics,'prediction_agreements':int((got.argmin(1)==reference.argmin(1)).sum()),'query_count':120,'max_score_abs_error':float(abs(got-reference).max())}
    b.dump('cuda_graph.json',row);print('CUDA graph',round(metrics['median_ms'],3),'ms',row['prediction_agreements'],'/120',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('engine',choices=['openvino','graph']);a=p.parse_args()
    try:ov_run() if a.engine=='openvino' else graph_run()
    except Exception as e:
        import traceback
        b.dump(a.engine+'_error.json',{'error':str(e),'traceback':traceback.format_exc()});raise
