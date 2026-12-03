from pathlib import Path
import hashlib,json,platform,importlib.metadata,shutil
R=Path(__file__).resolve().parent;P=R.parent
manifest=json.loads((R/'change_manifest.json').read_text(encoding='utf-8'))
for entry in manifest.values():
    source=Path(entry['source']);dest=R/'backup_previous'/source.name
    if not dest.exists():shutil.copy2(source,dest)
    assert source.read_bytes()==dest.read_bytes()
files=set()
for folder in [R/'strength',R/'resources',R/'reports']:
    files.update(p for p in folder.rglob('*') if p.is_file())
files.update(R.glob('*.py'))
for sub in ['dinov3_update_mechanism_20261201','dinov3_frozen_routes_20261201','dinov2_dinov3_tr20_20261201_1753','otdr_time_attention_20261130_1513','matched_resources_20261129_v2','photonics_revision_20261125','luc_dino_reconstruction_20261201']:
    folder=P/sub;files.update(folder.glob('*.py'));files.update(folder.glob('protocol*'));files.update(folder.glob('complete.json'))
files.update((Path('C:/Users/rong/phi-otdr-dualview-subspace/src')).rglob('*.py'))
files.add(Path('C:/Users/rong/.cache/huggingface/hub/models--timm--vit_small_patch16_dinov3.lvd1689m/snapshots/3bf4720a82ec2066db88137180ff1f83a675cef0/model.safetensors'))
for p in [P/'dinov3_update_mechanism_20261201/predictions/common_09_12_test.npz',P/'dinov3_update_mechanism_20261201/predictions/native_test.npz']:
    files.add(p)
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()
rows=[]
for p in sorted(files):
    if p.is_file():rows.append(dict(path=str(p),bytes=p.stat().st_size,sha256=digest(p)))
versions={n:importlib.metadata.version(n) for n in ['torch','timm','numpy','scipy','scikit-learn','pandas','matplotlib','python-docx','safetensors']}
(R/'provenance_manifest.json').write_text(json.dumps(dict(scope='Post-run local archival hashes; not a preregistration or independent rerun. New caches included, private raw dataset not copied.',python=platform.python_version(),packages=versions,files=rows),ensure_ascii=False,indent=2),encoding='utf-8')
print('Archived hashes',len(rows),'files',sum(z['bytes'] for z in rows),'bytes')
