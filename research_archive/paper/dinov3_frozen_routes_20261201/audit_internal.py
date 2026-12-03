"""Additional formula and direct-forward audit, no tuning or fitting."""
import json, hashlib
import numpy as np
import torch
import torch.nn.functional as F
import run_routes as r
@torch.inference_mode()
def main():
    torch.set_num_threads(6)
    gen=torch.Generator(device=r.D).manual_seed(612019)
    z=torch.randn(2,6,149,149,device=r.D,generator=gen)*3
    actual=r.entmax(z)
    # Independent monotone bisection of the entmax-1.5 normalization equation.
    half=z/2;upper=half.max(-1,keepdim=True).values;lower=upper-1
    for _ in range(45):
        mid=(lower+upper)/2
        total=(half-mid).clamp_min(0).square().sum(-1,keepdim=True)
        lower=torch.where(total>1,mid,lower);upper=torch.where(total>1,upper,mid)
    expected=(half-(lower+upper)/2).clamp_min(0).square()
    err=float((actual-expected).abs().max());assert err<1e-5,err
    model=r.b.timm.create_model('vit_small_patch16_dinov3',pretrained=False,num_classes=0,img_size=192,dynamic_img_size=True)
    model.load_state_dict(r.b.load_file(str(r.b.WEIGHT)),strict=True);model.eval().to(r.D)
    for p in model.parameters():p.requires_grad_(False)
    checks=[];projection_errors=[]
    for view in r.VIEWS:
        im=r.b.a.screen.make_images(r.b.a.TRACES[r.b.SUPPORT[:24]],view,192,r.D)
        for mode in ['update25_l1','update25_l4','shrink25_l1','shrink25_l4']:
            def alter(module,args,out):
                delta=out[:,5:]-args[0][:,5:]
                if mode.startswith('update'):
                    direction=delta.mean(1)
                    # Explicit projection using squared norm, independently of normalize().
                    norm2=direction.square().sum(-1,keepdim=True).clamp_min(1e-24)
                    independent=((delta*direction[:,None]).sum(-1,keepdim=True)/norm2[:,None])*direction[:,None]
                    unit=F.normalize(direction,dim=-1)
                    correction=(delta*unit[:,None]).sum(-1,keepdim=True)*unit[:,None]
                    relative=float((independent-correction).norm()/correction.norm().clamp_min(1e-12))
                    assert relative<1e-6,relative
                    projection_errors.append(relative)
                else:correction=delta
                new=out.clone();new[:,5:]=out[:,5:]-.25*correction
                assert torch.equal(new[:,:5],out[:,:5])
                return new
            hs=[model.blocks[i].register_forward_hook(alter) for i in (range(8,12) if mode.endswith('l4') else [11])]
            with torch.autocast('cuda',dtype=torch.float16):
                layers=model.forward_intermediates(im,indices=[8,9,10,11],norm=False,output_fmt='NLC',intermediates_only=True)
                out=r.b.raw_readout(layers).cpu().half().numpy().astype(np.float32)
            for h in hs:h.remove()
            cache=np.asarray(np.load(r.fp(mode,'support',view),mmap_mode='r')[:24],np.float32)
            error=float(abs(out-cache).max())
            assert error<1e-5,(mode,view,error)
            checks.append(dict(method=mode,view=view,independent_projection_full_forward_error=error))
    files=[r.R/'run_routes.py',r.R/'protocol.md',r.BASE/'run_comparison.py',r.R/'verify_report.py',r.R/'audit_internal.py',r.R/'run_controls.py',r.R/'control_protocol.md',
      r.R.parent/'dinov2_trainingfree_routes_20261130_1435/protocol.md',
      r.R.parent/'dino_internal_literature_20261201/interaction.txt',
      r.R.parent/'dino_internal_literature_20261201/recurrent.txt']
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    receipt=dict(passed=True,entmax_bisection_max_error=err,projection_formula_max_relative_error=max(projection_errors),update_checks=checks,source_sha256=hashes,
       precision_note='Independent FP32 projection rearrangement can move FP16 cached readout by one ULP (observed 0.0001220703125); compare formulas before quantization and direct forward with identical arithmetic separately.')
    (r.R/'checks/independent_formula_audit.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
    print(json.dumps(receipt))
if __name__=='__main__':main()
