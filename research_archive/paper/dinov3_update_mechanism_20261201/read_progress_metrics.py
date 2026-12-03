"""Read-only compact validation snapshot; never used for tuning."""
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent
for path in sorted((R/'predictions').glob('*_validation.npz')):
    z=np.load(path);y=z['query_labels'].astype(int);pred=z['predictions'][:,2]
    values=[]
    for p in pred:
        cm=np.bincount(6*y+p,minlength=36).reshape(6,6)
        values.append(100*np.mean(2*np.diag(cm)/(cm.sum(0)+cm.sum(1))))
    print(path.stem.removesuffix('_validation'),round(float(np.mean(values)),4))
