"""Retain separate models/rope/state buffers for interleaved graph timings."""
import pilot as p
import torch,numpy as np,types

@torch.inference_mode()
def main():
    torch.cuda.set_device(p.DEVICE)
    x,y,sp,_=p.b.data();qi=sp['validation'];qx=np.array(x[qi]);qy=y[qi]
    ti=np.concatenate([np.flatnonzero(qy==c)[:2] for c in range(6)]);tx=qx[ti]
    predictors=[];checks=[]
    for size in [192,160,128]:
        m=p.load_backbone(p.b.WEIGHT,p.DEVICE);grid=size//16
        rope=m.rope.get_embed(shape=(grid,grid)).detach()
        def fixed(self,shape=None,dtype=None,rope=rope,grid=grid):
            assert shape is None or tuple(shape)==(grid,grid)
            return rope if dtype is None else rope.to(dtype=dtype)
        m.rope.get_embed=types.MethodType(fixed,m.rope)
        state,_=p.fit(m,x,y,sp,size,0);packed=p.b.pack(state)
        for backend in (['default','cudnn'] if size==192 else ['default']):
            pred=p.capture(m,qx[:1],size,packed,backend)
            ref=np.load(p.ROOT/f'private_predictions_{size}_seed0.npz')['scores']
            got=np.concatenate([pred(qx[i:i+1]) for i in range(len(qi))])
            agreement=int((got.argmin(1)==ref.argmin(1)).sum())
            checks.append({'size':size,'backend':backend,'agreement':agreement,'count':len(qi),'max_score_difference':float(abs(got-ref).max())})
            assert agreement==len(qi)
            predictors.append((f'{size}_{backend}',pred))
            print('CHECK',checks[-1],flush=True)
    rows=[]
    for r in range(3):
        order=predictors[r:]+predictors[:r]
        for name,fn in order:
            row={'name':name,'round':r,**p.b.measure(lambda i:fn(tx[i:i+1]),p.DEVICE,reps=120)}
            rows.append(row);p.save('confirmed_timings.json',rows)
            print('TIMING',name,r,row['median_ms'],flush=True)
    p.save('timing_checks.json',checks)

if __name__=='__main__':main()
