"""Independent NumPy formula checks on actual native block updates."""
import json,hashlib
import numpy as np
import torch
import torch.nn.functional as F
import run_study as s
@torch.inference_mode()
def main():
    torch.set_num_threads(6)
    model=s.b.timm.create_model('vit_small_patch16_dinov3',pretrained=False,num_classes=0,img_size=192,dynamic_img_size=True)
    model.load_state_dict(s.b.load_file(str(s.b.WEIGHT)),strict=True);model.eval().to(s.D)
    for p in model.parameters():p.requires_grad_(False)
    directions=np.load(s.R/'checks/random_directions.npz')
    cap={};hooks=[]
    for i in range(12):
        def hook(mod,args,i=i):cap[i]=args[0]
        hooks.append(model.blocks[i].register_forward_pre_hook(hook))
    rows=[];fixture={};replays=[]
    for view in s.VIEWS:
        images=s.b.a.screen.make_images(s.b.a.TRACES[s.b.SUPPORT[:24]],view,192,s.D)
        with torch.autocast('cuda',dtype=torch.float16):
            layers=model.forward_intermediates(images,indices=list(range(12)),norm=False,output_fmt='NLC',intermediates_only=True)
        for i in range(12):
            delta=layers[i]-cap[i][:,5:]
            u=F.normalize(delta.mean(1),dim=-1)
            c=.25*(delta*u[:,None]).sum(-1,keepdim=True)*u[:,None]
            dn=delta.cpu().numpy().astype(np.float64)
            un=dn.mean(1);un/=np.maximum(np.linalg.norm(un,axis=-1,keepdims=True),1e-12)
            cn=.25*np.einsum('btd,bd->bt',dn,un)[...,None]*un[:,None]
            reference=c.cpu().numpy();relative=np.linalg.norm(reference-cn)/np.linalg.norm(cn)
            assert relative<2e-6,relative
            energy=np.linalg.norm(cn,axis=(-1,-2),keepdims=True)
            for kind in ['random0','random1','random2','energy_shrink','shuffle','opposite']:
                if kind.startswith('random'):
                    v=directions[kind][i].astype(np.float64)
                    z=np.einsum('btd,d->bt',dn,v)[...,None]*v
                    corr=z*(energy/np.linalg.norm(z,axis=(-1,-2),keepdims=True))
                elif kind=='energy_shrink':corr=dn*(energy/np.linalg.norm(dn,axis=(-1,-2),keepdims=True))
                elif kind=='shuffle':corr=cn[:,np.random.default_rng(38001+i).permutation(144)]
                else:corr=-cn
                e=float(np.max(abs(np.linalg.norm(corr,axis=(-1,-2),keepdims=True)-energy)/energy))
                assert e<1e-12
                rows.append(dict(view=view,block=i+1,method=kind,energy_error=e,projection_numpy_relative_error=float(relative)))
            if i in [0,4,8,11]:fixture[f'{view}_block{i+1}_delta']=dn[:2].astype(np.float32)
        def correct(mod,args,out):
            delta=out[:,5:]-args[0][:,5:]
            unit=F.normalize(delta.mean(1),dim=-1)
            corr=.25*(delta*unit[:,None]).sum(-1,keepdim=True)*unit[:,None]
            yy=out.clone();yy[:,5:]-=corr;return yy
        primary_hooks=[model.blocks[i].register_forward_hook(correct) for i in range(8,12)]
        with torch.autocast('cuda',dtype=torch.float16):
            direct=model.forward_intermediates(images,indices=[8,9,10,11],norm=False,output_fmt='NLC',intermediates_only=True)
            pred=s.b.raw_readout(direct).cpu().half().numpy().astype(np.float32)
        for hook in primary_hooks:hook.remove()
        ref=np.asarray(np.load(s.OLD/'features'/f'update25_l4_support_{view}.npy',mmap_mode='r')[:24],np.float32)
        er=float(abs(pred-ref).max());assert er<1e-5,er
        replays.append(dict(view=view,previous_primary_cache_error=er))
    for h in hooks:h.remove()
    np.savez_compressed(s.R/'checks/formula_fixtures.npz',**fixture)
    files=[s.R/'run_study.py',s.R/'protocol.md',s.R/'verify_report.py',s.R/'audit_controls.py',s.OLD/'run_routes.py']
    receipt=dict(passed=True,checks=rows,primary_replays=replays,source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},scope='Independent float64 NumPy geometry on native inputs plus extraction receipts for altered-state implementations')
    (s.R/'checks/numpy_formula_audit.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
    print(json.dumps(dict(passed=True,checks=len(rows),maximum_projection_error=max(x['projection_numpy_relative_error'] for x in rows))))
if __name__=='__main__':main()
