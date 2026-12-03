from pathlib import Path
import pandas as pd,numpy as np,json
R=Path(__file__).resolve().parent;O=R/'resources'
p=pd.read_csv(O/'preparation_raw.csv');i=pd.read_csv(O/'inference_raw.csv');m=pd.read_csv(O/'memory_raw.csv');s=pd.read_csv(O/'storage_raw.csv')
assert len(p)==60 and len(i)==2400 and len(m)==120 and len(s)==60
med=i.groupby(['seed','method','batch'],as_index=False).seconds.median()
rows=[]
for name in p.method.unique():
    a=p[p.method==name];z=s[s.method==name]
    row=dict(method=name,preparation_s=a.seconds.mean(),preparation_sd=a.seconds.std(),preparation_peak_mib=a.peak_bytes.mean()/2**20,preparation_peak_sd=a.peak_bytes.std()/2**20,parameters=int(z.parameters.iloc[0]),network_mib=z.network_bytes.mean()/2**20,state_mib=z.state_bytes.mean()/2**20)
    for batch in [1,24]:
        v=med[(med.method==name)&(med.batch==batch)].seconds*1000;u=m[(m.method==name)&(m.batch==batch)].peak_bytes/2**20
        row.update({f'b{batch}_ms':v.mean(),f'b{batch}_sd':v.std(),f'b{batch}_peak_mib':u.mean(),f'b{batch}_peak_sd':u.std()})
    rows.append(row)
summary=pd.DataFrame(rows);summary.to_csv(O/'summary.csv',index=False);med.to_csv(O/'inference_by_seed.csv',index=False)
(O/'summary.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
print(summary.to_string(index=False))
print('median load seconds',pd.read_csv(O/'model_loading_raw.csv').groupby('method').seconds.median().to_dict())
