"""Local TensorRT conversion and paired validation. No training."""
import sys,os,time,types,warnings
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'runtime'))
_dll=[]
for path in [ROOT/'runtime/tensorrt_libs']:
    if path.is_dir():_dll.append(os.add_dll_directory(str(path)))
import pilot as p
import torch,numpy as np
import tensorrt as trt

class Export(torch.nn.Module):
    def __init__(self,model):super().__init__();self.model=model
    def forward(self,x):return p.encode_images(self.model,x)

@torch.inference_mode()
def main():
    torch.cuda.set_device(p.DEVICE)
    x,y,sp,_=p.b.data();qi=sp['validation'];qx=np.array(x[qi]);qy=y[qi]
    ti=np.concatenate([np.flatnonzero(qy==c)[:2] for c in range(6)]);tx=qx[ti]
    m=p.load_backbone(p.b.WEIGHT,p.DEVICE);before=p.b.digest(m)
    rope=m.rope.get_embed(shape=(12,12)).detach()
    def fixed(self,shape=None,dtype=None):return rope if dtype is None else rope.to(dtype=dtype)
    m.rope.get_embed=types.MethodType(fixed,m.rope)
    im=p.im_pair(qx[:1],192)
    onnx_file=ROOT/'encoder_private.onnx';engine_file=ROOT/'encoder_private.engine'
    info={'version':trt.__version__,'no_training':True,'precision':'FP16 autocast export with FP32 readout; strongly typed engine','input_shape':[2,3,192,192]}
    if not onnx_file.exists():
        with warnings.catch_warnings(record=True) as caught:
            start=time.perf_counter()
            torch.onnx.export(Export(m).eval(),im,str(onnx_file),dynamo=False,opset_version=18,
                input_names=['images'],output_names=['features'],do_constant_folding=True)
            info['export_seconds']=time.perf_counter()-start
            info['export_warnings']=list(set(str(w.message) for w in caught))
        print('ONNX exported',flush=True)
    logger=trt.Logger(trt.Logger.WARNING)
    if not engine_file.exists():
        builder=trt.Builder(logger)
        flags=0
        if hasattr(trt.NetworkDefinitionCreationFlag,'STRONGLY_TYPED'):flags=1<<int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
        network=builder.create_network(flags)
        parser=trt.OnnxParser(network,logger)
        if not parser.parse_from_file(str(onnx_file)):
            raise RuntimeError('\n'.join(str(parser.get_error(i)) for i in range(parser.num_errors)))
        config=builder.create_builder_config();config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE,2*1024**3)
        config.builder_optimization_level=2
        start=time.perf_counter();serialized=builder.build_serialized_network(network,config)
        if serialized is None:raise RuntimeError('TensorRT engine build failed')
        info['build_seconds']=time.perf_counter()-start
        engine_file.write_bytes(bytes(serialized));print('Engine built',info['build_seconds'],flush=True)
    runtime=trt.Runtime(logger);engine=runtime.deserialize_cuda_engine(engine_file.read_bytes())
    ctx=engine.create_execution_context()
    names=[engine.get_tensor_name(i) for i in range(engine.num_io_tensors)]
    info['io']=[{'name':n,'shape':list(engine.get_tensor_shape(n)),'dtype':str(engine.get_tensor_dtype(n))} for n in names]
    input_name=next(n for n in names if engine.get_tensor_mode(n)==trt.TensorIOMode.INPUT)
    output_name=next(n for n in names if engine.get_tensor_mode(n)==trt.TensorIOMode.OUTPUT)
    dtype={trt.float32:torch.float32,trt.float16:torch.float16}
    static=im.to(dtype[engine.get_tensor_dtype(input_name)]).contiguous()
    features=torch.empty(tuple(engine.get_tensor_shape(output_name)),device=p.DEVICE,dtype=dtype[engine.get_tensor_dtype(output_name)])
    ctx.set_tensor_address(input_name,static.data_ptr());ctx.set_tensor_address(output_name,features.data_ptr())
    stream=torch.cuda.current_stream(p.DEVICE)
    def encode(xx):
        static.copy_(p.im_pair(xx,192))
        if not ctx.execute_async_v3(stream.cuda_stream):raise RuntimeError('TensorRT execution failed')
        return features.float()
    z=encode(qx[:1]);torch.cuda.synchronize(p.DEVICE)
    ref=p.encode_images(m,p.im_pair(qx[:1],192))
    info['first_feature_max_abs_error']=float(abs(z-ref).max());info['first_features_finite']=bool(torch.isfinite(z).all())
    if not info['first_features_finite']:raise RuntimeError('Nonfinite TensorRT features')
    p.save('tensorrt_engine_info.json',info)
    rows=[];timing_predictors=[]
    for seed in range(3):
        # Refit support with the deployed encoder; use the same support IDs / PCA RNG.
        ids=p.support_ids(y,sp['train'],seed,16);ff=[]
        for i in ids:ff.append(encode(np.array(x[i:i+1])).clone())
        ff=torch.stack(ff) # supports,views,patch,dim
        state={'views':{v:[] for v in p.VIEWS}}
        for vi,v in enumerate(p.VIEWS):
            for c in range(6):
                torch.manual_seed(61000+vi*10000+seed*100+p.SHOTS.index(16)*10+c)
                mean,basis=p.fit_pca(ff[np.flatnonzero(y[ids]==c),vi].reshape(-1,384))
                state['views'][v].append({'mean':mean,'basis':basis})
        packed=p.b.pack(state)
        def predict(xx,packed=packed):return p.score(encode(xx),packed).cpu().numpy().copy()
        scores=np.concatenate([predict(qx[i:i+1]) for i in range(len(qi))]);pr=scores.argmin(1)
        ref=np.load(ROOT/f'private_predictions_192_seed{seed}.npz')['predictions']
        row={'support_seed':seed,**p.metrics(qy,pr),'prediction_agreement_with_pytorch':int((pr==ref).sum()),'query_count':len(qi)}
        np.savez_compressed(ROOT/f'private_tensorrt_seed{seed}.npz',query_ids=qi,labels=qy,predictions=pr,scores=scores,support_ids=ids)
        rows.append(row);p.save('tensorrt_results.json',rows);print('TRT RESULT',row,flush=True)
        if seed==0:
            timing_predictors.append(('tensorrt_eager',predict))
            # Warm execution before capturing TensorRT and scoring together.
            for _ in range(5):predict(qx[:1])
            torch.cuda.synchronize(p.DEVICE)
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                ctx.execute_async_v3(torch.cuda.current_stream(p.DEVICE).cuda_stream)
                gs=p.score(features.float(),packed)
            def graph_predict(xx):
                static.copy_(p.im_pair(xx,192));graph.replay();return gs.cpu().numpy().copy()
            # A separate state is required for the PyTorch reference.
            pst,_=p.fit(m,x,y,sp,192,0);base=p.capture(m,qx[:1],192,p.b.pack(pst))
            timing_predictors.extend([('tensorrt_graph',graph_predict),('pytorch_graph',base)])
            got=np.concatenate([graph_predict(qx[i:i+1]) for i in range(len(qi))])
            info['graph_agreement_with_trt_eager']=int((got.argmin(1)==pr).sum())
            p.save('tensorrt_engine_info.json',info)
            # Time before changing TensorRT execution-context resources.
            times=[]
            for r in range(3):
                for name,fn in timing_predictors[r:]+timing_predictors[:r]:
                    tt={'name':name,'round':r,**p.b.measure(lambda i:fn(tx[i:i+1]),p.DEVICE,reps=120)}
                    times.append(tt);print('TRT TIMING',name,r,tt['median_ms'],flush=True)
            p.save('tensorrt_timings.json',times)
    info['weights_unchanged']=before==p.b.digest(m);info['no_gradients']=all(v.grad is None for v in m.parameters())
    p.save('tensorrt_engine_info.json',info)

if __name__=='__main__':
    try:main()
    except Exception as e:
        import traceback
        p.save('tensorrt_error.json',{'error':str(e),'traceback':traceback.format_exc()});raise
